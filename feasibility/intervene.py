"""Edit the J-space (the lens-readable 'whiteboard') and see whether answers follow.

Two datasets shipped with jlens:
  * flexible-generalization (positive control): one-hop prompts with the
    concept written in the prompt ("The capital of France is the city of").
    Swap France -> Canada in the J-space; success = the answer becomes Ottawa.
  * probe-swap (main test): 90 two-hop riddles with a hidden middle step and
    a swap partner (Brazil -> Mexico, so Portuguese -> Spanish).

Edits are made at every layer of the workspace band and every token position
(except the BOS attention sink), on the residual stream after each block:

  swap(s)       exchange the lens coordinates of A (the concept) and B (the
                swap partner) inside their 2-D span, then scale B's new
                coordinate by s.
  erase         project A's lens direction out.
  erase_absent  project B's direction out instead (B is not in the chain).
  sham          remove a random direction, with the same perturbation size
                as 'erase' at every position.

A token's lens direction at layer l is J_l^T (gamma * W_U[token]), unit
normalised: the residual direction that raises that token's lens logit.

Usage: python intervene.py --model 8b [--limit 10]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from contextlib import contextmanager
from pathlib import Path

import jlens
import torch
from common import (
    JLENS_DIR,
    LENS_FILES,
    MODELS,
    NUMBER_WORDS,
    ROOT,
    Item,
    build_chat_ids,
    is_correct,
    load_model,
)

BAND_LO = 0.5  # workspace band starts about halfway, from the readout runs


def band_layers(n_layers: int, source_layers: list[int], hi: float) -> list[int]:
    return [l for l in source_layers if BAND_LO <= l / n_layers < hi]


def concept_token(tok, word: str) -> int | None:
    """One token id per concept: the space-prefixed form, else the bare form."""
    for s in (" " + word, word):
        ids = tok(s, add_special_tokens=False).input_ids
        if len(ids) == 1:
            return ids[0]
    return None


class Directions:
    """Unit lens directions per (layer, token), computed on demand and cached."""

    def __init__(self, model, lens, layers):
        self.W = model._lm_head.weight.float()  # [V, d]
        self.gamma = model._final_norm.weight.float()  # [d]
        self.J = {l: lens.jacobians[l].to(self.W.device) for l in layers}
        self.cache: dict[tuple[int, int], torch.Tensor] = {}

    def contrast(self, layer: int, a: int, b: int) -> torch.Tensor:
        """Residual direction that raises lens logit(b) - logit(a)."""
        return self.J[layer].T @ (self.gamma * (self.W[b] - self.W[a]))

    def __call__(self, layer: int, token: int) -> torch.Tensor:
        key = (layer, token)
        if key not in self.cache:
            u = self.J[layer].T @ (self.gamma * self.W[token])
            self.cache[key] = u / u.norm()
        return self.cache[key]


def make_edit(kind: str, dirs: Directions, a: int, b: int, strength: float, gen: torch.Generator):
    """Return edit(h, layer) -> h' operating on fp32 [n_pos, d] residuals."""
    shams: dict = {}

    def edit(h: torch.Tensor, layer: int) -> torch.Tensor:
        ua, ub = dirs(layer, a), dirs(layer, b)
        if kind == "swap":
            U = torch.stack([ua, ub], dim=1)  # [d, 2]
            c = torch.linalg.solve(U.T @ U, (h @ U).T).T  # [n, 2] coords in span(U)
            c_new = torch.stack([c[:, 1], strength * c[:, 0]], dim=1)
            return h + (c_new - c) @ U.T
        if kind == "swap_diff":  # move A's amount onto B along (uB - uA)
            ca = (h @ ua).clamp(min=0)
            return h + strength * ca[:, None] * (ub - ua)
        if kind == "swap_sham":  # random direction, same size as swap_diff's push
            if ("swap_sham", layer) not in shams:
                r = torch.randn(h.shape[-1], generator=gen, device="cpu").to(h.device)
                shams[("swap_sham", layer)] = r / r.norm()
            size = strength * (h @ ua).clamp(min=0) * (ub - ua).norm()
            return h + size[:, None] * shams[("swap_sham", layer)]
        if kind in ("steer", "steer_sham"):  # push toward B, away from A
            key = ("steer", layer)
            if key not in shams:
                d = dirs.contrast(layer, a, b) if kind == "steer" else torch.randn(
                    h.shape[-1], generator=gen, device="cpu").to(h.device)
                shams[key] = d / d.norm()
            return h + strength * h.norm(dim=-1, keepdim=True) * shams[key]
        if kind == "erase":
            return h - (h @ ua)[:, None] * ua
        if kind == "erase_absent":
            return h - (h @ ub)[:, None] * ub
        if kind == "sham":
            if layer not in shams:
                r = torch.randn(h.shape[-1], generator=gen, device="cpu").to(h.device)
                shams[layer] = r / r.norm()
            return h - (h @ ua).abs()[:, None] * shams[layer]
        raise ValueError(kind)

    return edit


@contextmanager
def edit_hooks(model, layers, edit):
    """Apply ``edit`` to each band layer's output at every prompt position
    except BOS. Decode steps (one new token, KV cache) are left alone, so the
    edit changes what the model holds, not each word it then writes."""

    def hook_for(layer):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            if h.shape[1] == 1:
                return output
            new = h.clone()
            new[0, 1:] = edit(h[0, 1:].float(), layer).to(h.dtype)
            return new if torch.is_tensor(output) else (new, *output[1:])
        return hook

    handles = [model.layers[l].register_forward_hook(hook_for(l)) for l in layers]
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


def answer(hf, tok, ids) -> str:
    out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5,
                      do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def matches(completion: str, target: str) -> bool:
    return is_correct(completion, target) or (
        target.lower() in NUMBER_WORDS.values()
        and is_correct(completion, next(k for k, v in NUMBER_WORDS.items() if v == target.lower()))
    )


def load_positive_control():
    cats = json.loads((JLENS_DIR / "data/experiments/flexible-generalization.json").read_text())["categories"]
    for cat in cats:
        for func in cat["funcs"]:
            for a, b in itertools.permutations(cat["args"], 2):
                yield {
                    "name": f"{cat['name']}-{func['name']}-{a}-{b}",
                    "prompt": func["template"].format(arg=a),
                    "intermediate": a, "answer": func["answers"][a],
                    "swap_to": b, "swap_answer": func["answers"][b],
                }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "intervene"))
    ap.add_argument("--band_hi", type=float, nargs="+", default=[0.75, 0.9],
                    help="band upper ends (fraction of depth) to sweep")
    ap.add_argument("--edits", nargs="+", default=["swap:1,1.5,2,3", "erase:1", "erase_absent:1", "sham:1"],
                    help="kind:strength,strength,... for each edit kind")
    ap.add_argument("--formats", nargs="+", default=["raw", "chat_none", "chat_filler16"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    hf, tok = load_model(args.model)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(str(LENS_FILES[args.model]))
    bands = {hi: band_layers(model.n_layers, lens.source_layers, hi) for hi in args.band_hi}
    dirs = Directions(model, lens, sorted(set().union(*bands.values())))
    print(model, "bands", bands, flush=True)

    probe = json.loads((JLENS_DIR / "data/experiments/probe-swap.json").read_text())["items"]
    jobs = [("control", "raw", x) for x in load_positive_control()]
    jobs += [("probe", fmt, x) for x in probe for fmt in args.formats]
    if args.limit:
        jobs = [j for j in jobs if j[0] == "control"][: args.limit] + [j for j in jobs if j[0] == "probe"][: 3 * args.limit]

    edits = [("baseline", None, 0.0, None)]
    for hi, layers in bands.items():
        for spec in args.edits:
            kind, strengths = spec.split(":")
            edits += [(kind, kind, float(s), hi) for s in strengths.split(",")]

    out_path = Path(args.out_dir) / f"{args.model}{args.tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out_path.open("w") as f, torch.no_grad():
        for n, (dataset, fmt, x) in enumerate(jobs):
            a, b = concept_token(tok, x["intermediate"]), concept_token(tok, x["swap_to"])
            if a is None or b is None or a == b:
                continue
            if fmt == "raw":
                ids = model.encode(x["prompt"].rstrip())
            else:
                item = Item(x["name"], x["prompt"], x["answer"], (x["intermediate"],))
                ids, _ = build_chat_ids(tok, item, "none" if fmt == "chat_none" else "filler16")
                ids = ids.to(model.input_device)
            gen = torch.Generator().manual_seed(n)
            for label, kind, s, hi in edits:
                if dataset == "control" and label == "erase_absent":
                    continue
                if kind is None:
                    comp = answer(hf, tok, ids)
                else:
                    with edit_hooks(model, bands[hi], make_edit(kind, dirs, a, b, s, gen)):
                        comp = answer(hf, tok, ids)
                rec = {"model": args.model, "dataset": dataset, "format": fmt, "item": x["name"],
                       "edit": label, "strength": s, "band_hi": hi, "completion": comp,
                       "correct": matches(comp, x["answer"]), "swapped": matches(comp, x["swap_answer"])}
                f.write(json.dumps(rec) + "\n")
            if n % 50 == 0:
                print(f"[{n}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)

    summarize(out_path)


def summarize(path: Path) -> None:
    recs = [json.loads(l) for l in open(path)]
    base = {(r["dataset"], r["format"], r["item"]): r["correct"] for r in recs if r["edit"] == "baseline"}
    print(f"\n=== {path.stem}: rates on items answered correctly at baseline ===")
    print(f"{'dataset/format':22s} {'n':>4s} {'edit':14s} {'s':>4s} {'correct':>8s} {'->swap':>7s}")
    groups = sorted({(r["dataset"], r["format"]) for r in recs})
    for ds, fmt in groups:
        n_all = sum(1 for k in base if k[:2] == (ds, fmt))
        ok = {k for k, v in base.items() if v and k[:2] == (ds, fmt)}
        print(f"{ds + '/' + fmt:22s} baseline accuracy {len(ok)}/{n_all}")
        for hi, label, s in sorted({(r["band_hi"], r["edit"], r["strength"]) for r in recs if r["edit"] != "baseline"}):
            rs = [r for r in recs if (r["dataset"], r["format"], r["item"]) in ok
                  and r["edit"] == label and r["strength"] == s and r["band_hi"] == hi]
            if rs:
                print(f"{'band<' + str(hi):>22s} {len(rs):4d} {label:14s} {s:5.2f} "
                      f"{sum(r['correct'] for r in rs) / len(rs):8.2f} {sum(r['swapped'] for r in rs) / len(rs):7.2f}")


if __name__ == "__main__":
    main()
