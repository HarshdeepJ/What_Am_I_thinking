"""Feasibility check for the 3B-vs-8B extra-token study.

For one model, on the 93 multihop items shipped with jlens:
  1. Lens quality: min-over-layers J-lens rank of the bridge concept at the
     last token of the raw "Fact: ..." prompt (the paper's lens-eval setup).
  2. Behaviour: greedy answer accuracy with no extra tokens, with n filler
     tokens, and with the correct intermediate written out (ceiling).
  3. Readout: J-lens (and logit-lens) rank of the bridge concept at the answer
     position and at every prefilled position, for each condition.

Every lens number is paired with a null: the same measurement for the bridge
concept of a different item. A lens signal only counts if it beats that null.

Usage: python run_feasibility.py --model 3b [--limit 10]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import jlens
import torch
from common import (
    LENS_FILES,
    MODELS,
    ROOT,
    build_chat_ids,
    concept_token_ids,
    is_correct,
    load_items,
    load_model,
)
from jlens.hooks import ActivationRecorder

CONDITIONS = ["none", "filler16", "filler32", "written"]


def ranks_of(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """Best (lowest) 1-based vocabulary rank over ``ids``, per row of ``logits``."""
    if not ids:
        return torch.full((logits.shape[0],), -1, dtype=torch.long)
    vals = logits[:, ids]  # [P, k]
    ranks = (logits.unsqueeze(1) > vals.unsqueeze(-1)).sum(-1) + 1  # [P, k]
    return ranks.min(dim=1).values.cpu()


@torch.no_grad()
def readout(model, lens, input_ids, positions, concepts):
    """Per-layer ranks of each concept at ``positions``: {name: [layers][P]}."""
    layers = lens.source_layers
    with ActivationRecorder(model.layers, at=layers) as rec:
        model.forward(input_ids)
        acts = {l: rec.activations[l][0, positions].float() for l in layers}
    out = {f"{c}_{kind}": [] for c in concepts for kind in ("jlens", "logit")}
    for l in layers:
        for kind, resid in (("jlens", lens.transport(acts[l], l)), ("logit", acts[l])):
            logits = model.unembed(resid).float()
            for c, ids in concepts.items():
                out[f"{c}_{kind}"].append(ranks_of(logits, ids).tolist())
    return out


def summarize(records: list[dict], model_key: str) -> None:
    def pass_at(ranks, k):
        ranks = [r for r in ranks if r > 0]
        return sum(r <= k for r in ranks) / max(len(ranks), 1)

    def min_rank(per_layer, pos=None):
        vals = [row[pos] if pos is not None else min(row) for row in per_layer]
        return min(vals)

    print(f"\n=== {model_key}: {MODELS[model_key]} ===")
    qual = [r for r in records if r["kind"] == "lens_quality"]
    for c in ("true", "null"):
        rk = [min_rank(r[f"{c}_jlens"]) for r in qual]
        print(f"lens quality, raw prompt  {c:4s}: pass@1 {pass_at(rk, 1):.2f}  pass@10 {pass_at(rk, 10):.2f}")

    print(f"\n{'condition':10s} {'acc':>5s} | answer-pos J-lens pass@10 true/null | any-prefill pass@10 true/null")
    for cond in CONDITIONS:
        rs = [r for r in records if r["kind"] == "trial" and r["cond"] == cond]
        if not rs:
            continue
        acc = statistics.mean(r["correct"] for r in rs)
        ans = {c: [min_rank(r[f"{c}_jlens"], pos=-1) for r in rs] for c in ("true", "null")}
        anyp = {c: [min_rank(r[f"{c}_jlens"]) for r in rs] for c in ("true", "null")}
        print(
            f"{cond:10s} {acc:5.2f} | {pass_at(ans['true'], 10):.2f} / {pass_at(ans['null'], 10):.2f}"
            f"{'':22s}| {pass_at(anyp['true'], 10):.2f} / {pass_at(anyp['null'], 10):.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N items only")
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "feasibility"))
    args = ap.parse_args()

    torch.manual_seed(0)
    items = load_items()[: args.limit]
    hf, tok = load_model(args.model)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(str(LENS_FILES[args.model]))
    lens.jacobians = {l: J.cuda() for l, J in lens.jacobians.items()}
    print(model, lens, flush=True)

    out_path = Path(args.out_dir) / f"{args.model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    with out_path.open("w") as f:
        for i, item in enumerate(items):
            true_ids = concept_token_ids(tok, item.intermediates)
            # Null = the next item (starting halfway round) whose bridge concept
            # shares no token with this one; several items share e.g. Brazil.
            for j in range(len(items) // 2, len(items) + len(items) // 2):
                null_item = items[(i + j) % len(items)]
                null_ids = concept_token_ids(tok, null_item.intermediates)
                if null_ids and not set(null_ids) & set(true_ids):
                    break
            concepts = {"true": true_ids, "null": null_ids}

            # 1. Lens quality on the raw completion prompt, last token.
            ids = model.encode(item.prompt)
            rec = {"kind": "lens_quality", "model": args.model, "item": item.name,
                   "null_item": null_item.name, "concept_ids": concepts}
            rec.update(readout(model, lens, ids, [ids.shape[1] - 1], concepts))
            records.append(rec)
            f.write(json.dumps(rec) + "\n")

            # 2 + 3. Behaviour and readout per condition.
            for cond in CONDITIONS:
                ids, head_len = build_chat_ids(tok, item, cond)
                ids = ids.to(model.input_device)
                gen = hf.generate(
                    ids, attention_mask=torch.ones_like(ids), max_new_tokens=8,
                    do_sample=False, pad_token_id=tok.eos_token_id,
                )
                completion = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                positions = list(range(head_len, ids.shape[1]))  # prefill + cue
                rec = {
                    "kind": "trial", "model": args.model, "item": item.name,
                    "cond": cond, "target": item.target,
                    "n_prefill_tokens": len(positions), "completion": completion,
                    "correct": is_correct(completion, item.target),
                    "null_item": null_item.name,
                }
                rec.update(readout(model, lens, ids, positions, concepts))
                records.append(rec)
                f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"[{i + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)

    summarize(records, args.model)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
