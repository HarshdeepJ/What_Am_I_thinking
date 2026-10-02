"""Can the 3B do better if its J-space is pushed along the 8B's path?

Both Llamas share a tokenizer, so the J-lens reads them into the same
vocabulary. For each riddle (chat format, "Answer:" prefill) we run the 8B,
read its lens at the workspace band, and edit the 3B's band to follow it.
Edits touch only the band layers and the prompt positions the two prompts
share (the user turn onward; the system headers differ), during the prefill.

Conditions (each edit at strengths s, a fraction of the residual norm):
  baseline       no edit
  written        "Step: <bridge>" in the prefill (prompt-level hint)
  written_wrong  "Step: <wrong bridge>"
  inject_bridge  add the 3B lens direction of the true bridge (oracle)
  inject_wrong   same, for a wrong bridge (probe-swap partner / other item)
  inject_8b      same, for the 8B's own top band concept at the last position
                 (no labels needed: this is what "follow the 8B" can see)
  inject_8b_noans  same, with the answer tokens excluded from the pick
  inject_random  random direction, same size
  kl_8b          push the 3B's lens distribution toward the 8B's at the
                 matched relative depth, every shared position: the gradient
                 of CE(p_8B, p_3B) through the lens, normalised
  kl_8b_noans    same, with no push on the answer tokens (is it more than
                 copying the 8B's answer?)
  kl_shuffled    same, but toward the 8B's readout of a different riddle

Usage: python follow_8b.py [--limit 5]
       python follow_8b.py --items chains --conds kl_8b kl_8b_noans kl_shuffled \
           --strengths 0.02 --tag _confirm      (chain riddles; also socrates, known)
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import jlens
import torch
from jlens.hooks import ActivationRecorder
from common import (
    JLENS_DIR,
    LENS_FILES,
    NUMBER_WORDS,
    ROOT,
    Item,
    build_chat_ids,
    concept_token_ids,
    load_items,
    load_model,
)
from intervene import Directions, band_layers, concept_token, matches
from written_cost import score as written_score

BAND_HI = 0.75  # frozen band from the intervention runs (depth 0.5-0.75)


def load_jobs():
    """probe-swap riddles (have a same-category wrong bridge and its answer),
    then the multihop riddles not already in probe-swap (wrong bridge =
    another riddle's bridge, no wrong answer)."""
    probe = json.loads((JLENS_DIR / "data/experiments/probe-swap.json").read_text())["items"]
    jobs = [dict(set="probe", item=Item(x["name"], x["prompt"], x["answer"], (x["intermediate"],)),
                 wrong=x["swap_to"], wrong_answer=x["swap_answer"]) for x in probe]
    names = {x["name"] for x in probe}
    multi = [x for x in load_items() if x.name not in names]
    for i, x in enumerate(multi):
        other = next(y for k in range(7, 7 + len(multi))
                     if (y := multi[(i + k) % len(multi)]).intermediates[0] != x.intermediates[0])
        jobs.append(dict(set="multihop", item=x, wrong=other.intermediates[0], wrong_answer=None))
    return jobs


def load_chain_jobs():
    """Fresh riddles from data/items_chains.json (word families only; the lens
    can't read numeric intermediates), 2- and 3-step versions. The bridge is the
    last intermediate; the wrong bridge is the next item's in the same family."""
    raw = [x for x in json.loads((ROOT / "data/items_chains.json").read_text())
           if x["family"] != "arithmetic"]
    jobs = []
    for i, x in enumerate(raw):
        fam = [y for y in raw if y["family"] == x["family"]]
        for k in ("2", "3"):
            chain = x["chain"][k]
            other = next(y["chain"][k][-2] for y in fam[fam.index(x) + 1:] + fam
                         if y["chain"][k][-2] != chain[-2])
            jobs.append(dict(set=f"{x['family']}-k{k}", exact=x["exact"],
                             item=Item(f"{x['name']}-k{k}", x["prompts"][k], chain[-1], (chain[-2],)),
                             wrong=other, wrong_answer=None))
    return jobs


def load_socrates_jobs(tok, n: int = 600, seed: int = 0, known_only: bool = False):
    """Shortcut-free 2-hop prompts from SOCRATES v1 (Yang et al. 2024,
    data/external/SOCRATES_v1.csv): up to ``n`` rows (each a chain with its
    templates) sampled evenly across composition types. Answers are scored against all aliases.
    known_only: keep chains whose two single hops both models answer correctly
    (results/hop_filter/socrates_hops.json from hop_filter.py)."""
    import ast
    import csv
    import random

    rows = list(csv.DictReader(open(ROOT / "data/external/SOCRATES_v1.csv")))
    if known_only:
        hops = json.loads((ROOT / "results/hop_filter/socrates_hops.json").read_text())
        rows = [r for r in rows if all(hops[r[h]][m] for h in ("r1(e1).prompt", "r2(e2).prompt") for m in ("3b", "8b"))]
    by_type: dict[str, list] = {}
    seen = set()
    for r in rows:
        if r["eid"] in seen:
            continue
        seen.add(r["eid"])
        by_type.setdefault(r["fact_comp_type"], []).append(r)
    rng = random.Random(seed)
    picked = []
    pools = [rng.sample(v, len(v)) for _, v in sorted(by_type.items())]
    while len(picked) < n and any(pools):
        for pool in pools:
            if pool and len(picked) < n:
                picked.append(pool.pop())
    jobs = []
    for r in picked:
        aliases = sorted({a for group in ast.literal_eval(r["e3.aliases"]) for a in group}
                         | set(ast.literal_eval(r["e3.minimal_aliases"])))
        bridges = tuple(dict.fromkeys([r["e2.value"], *ast.literal_eval(r["e2.minimal_aliases"])]))
        same = [x for x in picked if x["r1.category"] == r["r1.category"] and x["e2.value"] != r["e2.value"]]
        jobs.append(dict(set=f"socrates-{r['rough_fact_comp_type']}", aliases=aliases, max_new=10,
                         item=Item(f"soc-{r['uid']}", r["r2(r1(e1)).prompt"], r["e3.value"], bridges),
                         wrong=rng.choice(same)["e2.value"] if same else picked[0]["e2.value"], wrong_answer=None))
    return jobs


def load_known_jobs(split: str = "test", known_only: bool = True):
    """Two-hop riddles over well-known facts (data/items_known.json, see
    items_known.py). known_only: keep riddles whose two single hops both models
    answer correctly (results/known/checks.json from check_known.py). The wrong
    bridge is another riddle's country/creator in the same family."""
    items = [i for i in json.loads((ROOT / "data/items_known.json").read_text()) if i["split"] == split]
    if known_only:
        checks = json.loads((ROOT / "results/known/checks.json").read_text())
        items = [i for i in items if all(checks[i["name"]][m][h] for m in ("3b", "8b") for h in ("hop1", "hop2"))]
    jobs = []
    for n, i in enumerate(items):
        other = next((o["bridge"] for o in items[n + 1:] + items[:n]
                      if o["family"] == i["family"] and o["bridge"] != i["bridge"]), i["bridge"])
        jobs.append(dict(set=i["family"], aliases=i["aliases"], max_new=10,
                         item=Item(i["name"], i["prompt"], i["target"], tuple(i["bridge_aliases"])),
                         wrong=other, wrong_answer=None))
    return jobs


def score(completion: str, target: str, exact: bool, aliases: list[str] | None = None) -> bool:
    if aliases:
        text = completion.strip().lstrip("*_\"' ").lower().removeprefix("the ")
        first = text.split("\n")[0].strip().rstrip(".,;:!")
        names = [a.lower().removeprefix("the ") for a in aliases]
        # also accept a multi-word answer cut short by the "single word"
        # instruction ("Egyptian" for "Egyptian pound")
        return any(text.startswith(a) or (" " in a and first and (a + " ").startswith(first + " "))
                   for a in names)
    return written_score(completion, target, exact) or (not exact and matches(completion, target))


def generate(hf, tok, ids, n: int) -> str:
    out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                      do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def common_suffix(a: torch.Tensor, b: torch.Tensor) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


class Side:
    """One model with its lens and band."""

    def __init__(self, key: str):
        self.hf, self.tok = load_model(key)
        self.model = jlens.from_hf(self.hf, self.tok)
        self.lens = jlens.JacobianLens.load(str(LENS_FILES[key]))
        self.band = band_layers(self.model.n_layers, self.lens.source_layers, BAND_HI)
        self.dirs = Directions(self.model, self.lens, self.band)
        self.dirs.J = {l: J.float() for l, J in self.dirs.J.items()}

    def ids(self, item: Item, cond="none") -> torch.Tensor:
        return build_chat_ids(self.tok, item, cond)[0].to(self.model.input_device)

    @torch.no_grad()
    def band_residuals(self, ids) -> dict[int, torch.Tensor]:
        with ActivationRecorder(self.model.layers, at=self.band) as rec:
            self.model.forward(ids)
            return {l: rec.activations[l][0].float() for l in self.band}

    def lens_logits(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        return self.model.unembed(h @ self.dirs.J[layer].T).float()


def kl_direction(side: Side, h: torch.Tensor, layer: int, p_target: torch.Tensor,
                 skip: list[int] | None = None) -> torch.Tensor:
    """Residual direction that lowers CE(p_target, lens softmax) at ``layer``
    (the norm's Jacobian is ignored). h: [n, d], p_target: [n, V]. Tokens in
    ``skip`` (the answer) get no push either way."""
    p = torch.softmax(side.lens_logits(h, layer), dim=-1)
    diff = p_target - p
    if skip:
        diff[:, skip] = 0
    g = (diff @ side.dirs.W) * side.dirs.gamma
    return g @ side.dirs.J[layer]


@contextmanager
def suffix_hooks(model, layers, n_suffix: int, edit):
    """Apply ``edit(h, layer)`` to the last ``n_suffix`` prompt positions of each
    band layer during the prefill; decode steps are left alone."""

    def hook_for(layer):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            if h.shape[1] == 1:
                return output
            new = h.clone()
            new[0, -n_suffix:] = edit(h[0, -n_suffix:].float(), layer).to(h.dtype)
            return new if torch.is_tensor(output) else (new, *output[1:])
        return hook

    handles = [model.layers[l].register_forward_hook(hook_for(l)) for l in layers]
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


def push(h: torch.Tensor, d: torch.Tensor, s: float) -> torch.Tensor:
    d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return h + s * h.norm(dim=-1, keepdim=True) * d


def min_rank(logits_by_layer: dict[int, torch.Tensor], ids: list[int]) -> int | None:
    """Best rank (0 = top) of any of ``ids`` over layers, at the last position."""
    if not ids:
        return None
    best = None
    for z in logits_by_layer.values():
        r = int((z[-1] > z[-1, ids].max()).sum())
        best = r if best is None else min(best, r)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.04])
    ap.add_argument("--tag", default="")
    ap.add_argument("--items", choices=["jlens", "chains", "socrates", "known"], default="jlens")
    ap.add_argument("--n_items", type=int, default=600, help="socrates: number of fact chains")
    ap.add_argument("--known_only", action="store_true", help="socrates: both hops known by both models")
    ap.add_argument("--conds", nargs="+", default=None, help="subset of conditions (default: all)")
    args = ap.parse_args()
    want = lambda c: args.conds is None or c in args.conds

    big, small = Side("8b"), Side("3b")
    assert big.tok.get_vocab() == small.tok.get_vocab(), "tokenizers differ"
    # 3B band layer -> 8B band layer at the nearest relative depth
    layer_map = {l: min(big.band, key=lambda m: abs(m / big.model.n_layers - l / small.model.n_layers))
                 for l in small.band}
    print("3B band", small.band, "8B band", big.band, "map", layer_map, flush=True)

    jobs = {"jlens": load_jobs, "chains": load_chain_jobs,
            "socrates": lambda: load_socrates_jobs(small.tok, args.n_items, known_only=args.known_only),
            "known": lambda: load_known_jobs("test")}[args.items]()
    if args.limit:
        jobs = jobs[: args.limit] + [j for j in jobs if j["set"] == "multihop"][: args.limit]
    tok = small.tok
    t0 = time.time()

    # Pass 1: the 8B's band readout at the last position for every riddle, to
    # pick its top concept relative to the average riddle (drops generic tokens).
    last_lp = []
    with torch.no_grad():
        for j in jobs:
            res = big.band_residuals(big.ids(j["item"]))
            lp = torch.stack([torch.log_softmax(big.lens_logits(res[l][-1:], l)[0], -1) for l in big.band])
            last_lp.append(lp.mean(0).cpu())
    mean_lp = torch.stack(last_lp).mean(0)
    print(f"pass 1 done {time.time() - t0:.0f}s", flush=True)

    def p8_suffix(item: Item, n: int) -> dict[int, torch.Tensor]:
        res = big.band_residuals(big.ids(item))
        return {l3: torch.softmax(big.lens_logits(res[l8][-n:], l8), -1) for l3, l8 in layer_map.items()}

    out_path = ROOT / "results" / "follow_8b" / f"follow{args.tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f, torch.no_grad():
        for n_job, j in enumerate(jobs):
            item = j["item"]
            a = concept_token(tok, item.intermediates[0])
            w = concept_token(tok, j["wrong"])
            needs_bridge = any(want(c) for c in ("inject_bridge", "inject_wrong", "written", "written_wrong"))
            if needs_bridge and (a is None or w is None or a == w):
                continue
            ids3, ids8 = small.ids(item), big.ids(item)
            n_suf = common_suffix(ids3[0], ids8[0])
            prompt_toks = set(ids3[0].tolist())
            pick = last_lp[n_job] - mean_lp
            pick[list(prompt_toks)] = -1e9
            top8 = int(pick.argmax())
            bridge_ids = concept_token_ids(tok, item.intermediates)
            ans_ids = concept_token_ids(tok, (item.target, NUMBER_WORDS.get(item.target, item.target)))
            pick[ans_ids] = -1e9
            top8_noans = int(pick.argmax())

            res3 = small.band_residuals(ids3)
            lens3 = {l: small.lens_logits(res3[l], l) for l in small.band}
            res8 = big.band_residuals(ids8)
            lens8 = {l: big.lens_logits(res8[l], l) for l in big.band}
            p8 = {l3: torch.softmax(lens8[l8][-n_suf:], -1) for l3, l8 in layer_map.items()}
            # chains: skip past the same riddle's other length (and its family)
            step = 1 if args.items == "jlens" else 41
            other = next(o["item"] for k in range(step, step + len(jobs))
                         if (o := jobs[(n_job + k) % len(jobs)])["item"].intermediates[0] != item.intermediates[0])
            n_oth = min(n_suf, common_suffix(small.ids(other)[0], big.ids(other)[0]))
            p8_oth = {l: torch.cat([p8[l][: n_suf - n_oth], q], 0) for l, q in p8_suffix(other, n_oth).items()}

            meta = {"set": j["set"], "item": item.name, "target": item.target, "bridge": item.intermediates[0],
                    "wrong": j["wrong"], "top8": tok.decode([top8]), "top8_is_bridge": top8 in bridge_ids,
                    "top8_is_answer": top8 in ans_ids, "top8_noans": tok.decode([top8_noans]),
                    "top8_noans_is_bridge": top8_noans in bridge_ids,
                    "rank3": min_rank(lens3, bridge_ids), "rank8": min_rank(lens8, bridge_ids), "n_suffix": n_suf}

            def record(cond, s, comp):
                rec = {**meta, "cond": cond, "strength": s, "completion": comp,
                       "correct": score(comp, item.target, j.get("exact", False), j.get("aliases")),
                       "wrong_answer": bool(j["wrong_answer"]) and matches(comp, j["wrong_answer"])}
                f.write(json.dumps(rec) + "\n")

            record("baseline_8b", 0.0, generate(big.hf, tok, ids8, j.get("max_new", 5)))
            record("baseline", 0.0, generate(small.hf, tok, ids3, j.get("max_new", 5)))
            if want("written"):
                record("written", 0.0, generate(small.hf, tok, small.ids(item, "written"), j.get("max_new", 5)))
            if want("written_wrong"):
                wrong_item = Item(item.name, item.prompt, item.target, (j["wrong"],))
                record("written_wrong", 0.0, generate(small.hf, tok, small.ids(wrong_item, "written"), j.get("max_new", 5)))

            gen = torch.Generator().manual_seed(n_job)
            rand = {l: torch.randn(small.model.d_model, generator=gen).to(ids3.device) for l in small.band}
            edits = {
                "inject_bridge": lambda h, l: small.dirs(l, a).expand_as(h),
                "inject_wrong": lambda h, l: small.dirs(l, w).expand_as(h),
                "inject_8b": lambda h, l: small.dirs(l, top8).expand_as(h),
                "inject_8b_noans": lambda h, l: small.dirs(l, top8_noans).expand_as(h),
                "inject_random": lambda h, l: rand[l].expand_as(h),
                "kl_8b": lambda h, l: kl_direction(small, h, l, p8[l]),
                "kl_8b_noans": lambda h, l: kl_direction(small, h, l, p8[l], ans_ids),
                "kl_shuffled": lambda h, l: kl_direction(small, h, l, p8_oth[l]),
            }
            for cond, direction in edits.items():
                if not want(cond):
                    continue
                for s in args.strengths:
                    edit = lambda h, l, d=direction, s=s: push(h, d(h, l), s)
                    with suffix_hooks(small.model, small.band, n_suf, edit):
                        record(cond, s, generate(small.hf, tok, ids3, j.get("max_new", 5)))
            if n_job % 20 == 0:
                print(f"[{n_job}/{len(jobs)}] {time.time() - t0:.0f}s n_suffix={n_suf} top8={meta['top8']!r}", flush=True)

    summarize(out_path)


def summarize(path: Path) -> None:
    recs = [json.loads(l) for l in open(path)]
    by = {}
    for r in recs:
        by.setdefault(r["item"], {})[(r["cond"], r["strength"])] = r
    def has_bridge(b):
        r = b[("baseline", 0.0)]["rank3"]
        return r is not None and r < 10

    groups = {
        "3B wrong, 8B right, bridge in 3B top-10": lambda b: not b[("baseline", 0.0)]["correct"] and b[("baseline_8b", 0.0)]["correct"] and has_bridge(b),
        "3B wrong, 8B right, bridge absent": lambda b: not b[("baseline", 0.0)]["correct"] and b[("baseline_8b", 0.0)]["correct"] and not has_bridge(b),
        "3B wrong, 8B wrong": lambda b: not b[("baseline", 0.0)]["correct"] and not b[("baseline_8b", 0.0)]["correct"],
        "3B right (harm check)": lambda b: b[("baseline", 0.0)]["correct"],
    }
    conds = sorted({k for b in by.values() for k in b if k[0] not in ("baseline", "baseline_8b")})
    print(f"\n=== {path.stem}: accuracy by group (n items) ===")
    for k in ("top8_is_bridge", "top8_is_answer", "top8_noans_is_bridge"):
        print(f"{k}: {sum(b[('baseline', 0.0)][k] for b in by.values())} / {len(by)}")
    for name, pred in groups.items():
        items = [b for b in by.values() if pred(b)]
        print(f"\n{name}: n={len(items)}")
        for c in conds:
            rs = [b[c] for b in items if c in b]
            if rs:
                print(f"  {c[0]:15s} {c[1]:6.3f}  acc {sum(r['correct'] for r in rs) / len(rs):5.2f}"
                      f"  wrong-ans {sum(r['wrong_answer'] for r in rs):3d}")


if __name__ == "__main__":
    main()
