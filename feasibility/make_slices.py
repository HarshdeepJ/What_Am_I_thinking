"""Visualise what the model is 'thinking' on a few riddles.

Writes, per riddle and condition:
  - an interactive jlens slice page (position x layer grid of the lens's top
    word, with rank tracking for the bridge concept and the answer pinned);
  - the layer-by-layer rank of the bridge concept and of the answer at the
    answer position, collected in trajectories.json for plot_thinking.py.

Usage: python make_slices.py --model 8b [--limit 5] [--conds none filler16]
"""

import argparse
import json

import jlens
import torch
from common import (
    LENS_FILES,
    NUMBER_WORDS,
    ROOT,
    assistant_prefix,
    build_chat_ids,
    concept_token_ids,
    load_items,
    load_model,
)
from jlens.hooks import ActivationRecorder
from jlens.vis import build_page, compute_slice
from run_feasibility import ranks_of

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--limit", type=int, default=5)
ap.add_argument("--conds", nargs="+", default=["none", "filler16"])
args = ap.parse_args()

out_dir = ROOT / "results" / "slices" / args.model
out_dir.mkdir(parents=True, exist_ok=True)
hf, tok = load_model(args.model)
model = jlens.from_hf(hf, tok)
lens = jlens.JacobianLens.load(str(LENS_FILES[args.model]))
lens.jacobians = {l: J.cuda() for l, J in lens.jacobians.items()}

trajectories = []
for item in load_items()[: args.limit]:
    bridge_ids = concept_token_ids(tok, item.intermediates)
    answer_ids = concept_token_ids(
        tok, (item.target,) + ((NUMBER_WORDS[item.target],) if item.target in NUMBER_WORDS else ())
    )
    for cond in args.conds:
        ids, head_len = build_chat_ids(tok, item, cond)
        # model.encode() adds its own BOS, so hand it the text without one.
        text = tok.decode(ids[0], skip_special_tokens=False).removeprefix(tok.bos_token)
        n_show = ids.shape[1] - head_len + 45  # the question plus the prefill

        slice_data = compute_slice(
            model, lens, text, top_n=10, last_n_tokens=n_show, mask_display=True, max_tracked=40,
            pinned_token_ids=set(bridge_ids) | set(answer_ids),
        )
        page, _, _ = build_page(
            slice_data, text,
            title=f"{item.name} [{cond}] - Llama {args.model.upper()}",
            description=(
                f"{item.sentence} ___  | bridge: {item.intermediates[0]}"
                f"  | answer: {item.target}  | prefill: {assistant_prefix(cond, item)!r}"
            ),
        )
        (out_dir / f"{item.name}__{cond}.html").write_text(page)

        # Bridge and answer rank at the answer position, every layer.
        ids = ids.to(model.input_device)
        layers = lens.source_layers
        with ActivationRecorder(model.layers, at=layers) as rec, torch.no_grad():
            model.forward(ids)
            acts = {l: rec.activations[l][0, -1:].float() for l in layers}
        row = {"model": args.model, "item": item.name, "cond": cond,
               "bridge": item.intermediates[0], "answer": item.target, "layers": layers}
        for kind in ("jlens", "logit"):
            for name, cids in (("bridge", bridge_ids), ("answer", answer_ids)):
                row[f"{name}_{kind}"] = [
                    ranks_of(
                        model.unembed(lens.transport(acts[l], l) if kind == "jlens" else acts[l]).float(),
                        cids,
                    ).item()
                    for l in layers
                ]
        trajectories.append(row)
        print(item.name, cond, "done", flush=True)

(out_dir / "trajectories.json").write_text(json.dumps(trajectories))
print(f"Wrote {len(trajectories)} pages and trajectories to {out_dir}")
