"""Train the 3B to follow the 8B's J-space (LoRA), then re-test it.

Arms (same prompts, steps and LoRA; no answer labels anywhere):
  none          no training (the 3B as it is)
  logit         KL(8B output || 3B output): ordinary distillation
  jspace        KL(8B lens || 3B lens) at matched relative depths in the band
  jspace_shuf   same, but the teacher readout comes from a different prompt
                (control: does the item-specific 8B path matter?)
  both          logit + jspace

Training prompts (no answers used as targets): --data known (default) uses the
train split of data/items_known.json (countries disjoint from the test split);
--data socrates uses SOCRATES chains sharing no entity with the eval chains.
--teacher_correct keeps only riddles the 8B answers correctly (answers used
only for this selection). All in chat format with the "Answer:" prefill, plus
wikitext paragraphs the 3B lens was not fitted on. Losses cover the positions the two
models' prompts share (the system headers differ), skipping BOS.

Eval: the 3B's greedy answer on (a) the jlens riddles (probe-swap + multihop,
a different source from training) and (b) the test split of the chosen source
(known: riddles whose hops both models know); plus held-out wikitext NLL.

Usage: python jdistill.py --arms none logit jspace jspace_shuf both [--limit 20]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from common import ROOT, Item
from follow_8b import Side, common_suffix, generate, load_jobs, load_known_jobs, load_socrates_jobs, score
from jlens.hooks import ActivationRecorder

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T @ self.B.T) * self.scale).to(x.dtype)


def add_lora(hf, rank: int, alpha: float) -> list[LoRALinear]:
    for p in hf.parameters():
        p.requires_grad_(False)
    mods = []
    for layer in hf.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in LORA_TARGETS:
                if isinstance(getattr(parent, name, None), nn.Linear):
                    m = LoRALinear(getattr(parent, name), rank, alpha)
                    setattr(parent, name, m)
                    mods.append(m)
    return mods


def reset_lora(mods: list[LoRALinear], seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for m in mods:
        with torch.no_grad():
            m.A.copy_(torch.randn(m.A.shape, generator=g) / math.sqrt(m.A.shape[1]))
            m.B.zero_()


def chain_items():
    raw = json.loads((ROOT / "data/items_chains.json").read_text())
    return [Item(f"{x['name']}-k{k}", x["prompts"][k], x["chain"][k][-1], (x["chain"][k][-2],))
            for x in raw for k in ("2", "3")]


def socrates_train(eval_jobs, n: int, known_only: bool = False):
    """SOCRATES rows that share no entity (e1, e2 or e3) with an eval row, so no
    eval fact is distilled. Returns jobs with answer aliases (used only to
    select prompts, never as targets)."""
    import ast
    import csv

    rows = list(csv.DictReader(open(ROOT / "data/external/SOCRATES_v1.csv")))
    if known_only:
        hops = json.loads((ROOT / "results/hop_filter/socrates_hops.json").read_text())
        rows = [r for r in rows if all(hops[r[h]][m] for h in ("r1(e1).prompt", "r2(e2).prompt") for m in ("3b", "8b"))]
    eval_uids = {j["item"].name.removeprefix("soc-") for j in eval_jobs}
    ev = [r for r in rows if r["uid"] in eval_uids]
    banned = {r[f"e{i}.value"] for r in ev for i in (1, 2, 3)}
    out, seen = [], set()
    for r in random.Random(0).sample(rows, len(rows)):
        if r["eid"] in seen or any(r[f"e{i}.value"] in banned for i in (1, 2, 3)):
            continue
        seen.add(r["eid"])
        aliases = sorted({a for g in ast.literal_eval(r["e3.aliases"]) for a in g}
                         | set(ast.literal_eval(r["e3.minimal_aliases"])) | {r["e3.value"]})
        out.append(dict(item=Item(f"soc-{r['uid']}", r["r2(r1(e1)).prompt"], r["e3.value"], (r["e2.value"],)),
                        aliases=aliases, max_new=10))
    return out[:n]


def wiki_ids(tok, texts, max_len=128):
    return [torch.tensor([tok(t, truncation=True, max_length=max_len).input_ids]) for t in texts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["none", "logit", "jspace", "jspace_shuf", "both"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n_wiki", type=int, default=300)
    ap.add_argument("--data", choices=["socrates", "known"], default="known",
                    help="riddle source for training and the second eval set")
    ap.add_argument("--n_socrates", type=int, default=600, help="SOCRATES training prompts (before filtering)")
    ap.add_argument("--known_only", action="store_true", help="SOCRATES rows whose hops both models know (train and eval)")
    ap.add_argument("--teacher_correct", action="store_true", help="train only on riddles the 8B answers correctly")
    ap.add_argument("--chains", action="store_true", help="also train on the chain riddles")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: few prompts and eval items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    big, small = Side("8b"), Side("3b")
    tok = small.tok
    layer_map = {l: min(big.band, key=lambda m: abs(m / big.model.n_layers - l / small.model.n_layers))
                 for l in small.band}
    lora = add_lora(small.hf, args.rank, 2 * args.rank)
    print("3B band", small.band, "map", layer_map, "LoRA modules", len(lora), flush=True)

    # --- data: (ids3, ids8, n positions to train on) -------------------------
    if args.data == "known":  # test split, hops known by both models / train split, other countries
        soc_eval = load_known_jobs("test", known_only=True)
        train_jobs = load_known_jobs("train", known_only=False)
    else:
        soc_eval = load_socrates_jobs(tok, 600, known_only=args.known_only)
        train_jobs = socrates_train(soc_eval, args.n_socrates, args.known_only)
    eval_jobs = load_jobs() + soc_eval
    print(f"{args.data} train riddles {len(train_jobs)}, eval {len(soc_eval)}", flush=True)
    if args.teacher_correct:
        with torch.no_grad():
            train_jobs = [j for j in train_jobs if score(
                generate(big.hf, tok, big.ids(j["item"]), j["max_new"]), j["item"].target, False, j["aliases"])]
        print(f"  of which the 8B answers correctly: {len(train_jobs)}", flush=True)
    train_items = [j["item"] for j in train_jobs] + (chain_items() if args.chains else [])
    wiki = json.loads((ROOT / "data/lens_fit_prompts.json").read_text())
    wiki_train, wiki_test = wiki[400:400 + args.n_wiki], wiki[950:1000]  # lens fit used [:400]
    if args.limit:
        train_items, wiki_train = train_items[: args.limit], wiki_train[: args.limit]
        eval_jobs, wiki_test = eval_jobs[: args.limit] + soc_eval[: args.limit], wiki_test[:5]
    examples = []
    for item in train_items:
        i3, i8 = small.ids(item).cpu(), big.ids(item).cpu()
        examples.append((i3, i8, common_suffix(i3[0], i8[0])))
    for ids in wiki_ids(tok, wiki_train):
        examples.append((ids, ids, ids.shape[1] - 1))
    test_wiki = wiki_ids(tok, wiki_test)
    print(f"train examples {len(examples)} ({len(train_items)} riddles), eval items {len(eval_jobs)}", flush=True)

    dev = small.model.input_device

    @torch.no_grad()
    def teacher(i8, n):
        """8B lens log-probs per mapped 3B layer and output log-probs, last n positions."""
        with ActivationRecorder(big.model.layers, at=big.band) as rec:
            logits = big.hf(i8.to(dev)).logits[0, -n:].float()
            lens = {l3: F.log_softmax(big.lens_logits(rec.activations[l8][0, -n:].float(), l8), -1)
                    for l3, l8 in layer_map.items()}
        return lens, F.log_softmax(logits, -1)

    def kl(t_logp, s_logp):  # KL(teacher || student), mean over positions
        return (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()

    out_dir = ROOT / "results" / "jdistill"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (out_dir / f"eval{args.tag}.jsonl").open("a")

    for arm in args.arms:
        reset_lora(lora, args.seed)
        rng = random.Random(args.seed)
        t0 = time.time()
        if arm != "none":
            opt = torch.optim.AdamW([p for m in lora for p in (m.A, m.B)], lr=args.lr, weight_decay=0.0)
            n_steps = args.epochs * len(examples) // args.accum
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / n_steps))
            step, run = 0, []
            for ep in range(args.epochs):
                order = list(range(len(examples)))
                rng.shuffle(order)
                for k, idx in enumerate(order):
                    i3, i8, n = examples[idx]
                    if arm == "jspace_shuf":  # teacher readout of another prompt, aligned from the end
                        o3, o8, on = examples[rng.choice([o for o in order if o != idx])]
                        n = min(n, on)
                        t_lens, t_out = teacher(o8, n)
                    else:
                        t_lens, t_out = teacher(i8, n)
                    with ActivationRecorder(small.model.layers, at=small.band) as rec:
                        s_logits = small.hf(i3.to(dev)).logits[0, -n:].float()
                        loss = 0.0
                        if arm in ("logit", "both"):
                            loss = loss + kl(t_out, F.log_softmax(s_logits, -1))
                        if arm in ("jspace", "jspace_shuf", "both"):
                            js = sum(kl(t_lens[l], F.log_softmax(small.lens_logits(rec.activations[l][0, -n:].float(), l), -1))
                                     for l in small.band) / len(small.band)
                            loss = loss + js
                    (loss / args.accum).backward()
                    run.append(float(loss.detach()))
                    if (k + 1) % args.accum == 0:
                        torch.nn.utils.clip_grad_norm_([p for m in lora for p in (m.A, m.B)], 1.0)
                        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                        step += 1
                        if step % 20 == 0:
                            print(f"[{arm}] ep {ep} step {step}/{n_steps} loss {sum(run) / len(run):.3f} {time.time() - t0:.0f}s", flush=True)
                            run = []
            torch.save({i: (m.A.detach().cpu(), m.B.detach().cpu()) for i, m in enumerate(lora)},
                       out_dir / f"lora_{arm}{args.tag}.pt")

        # --- eval ------------------------------------------------------------
        with torch.no_grad():
            nll = []
            for ids in test_wiki:
                lg = small.hf(ids.to(dev)).logits[0, :-1].float()
                nll.append(float(F.cross_entropy(lg, ids[0, 1:].to(dev))))
            acc = {}
            for j in eval_jobs:
                comp = generate(small.hf, tok, small.ids(j["item"]), j.get("max_new", 5))
                ok = score(comp, j["item"].target, j.get("exact", False), j.get("aliases"))
                src = "jlens" if j["set"] in ("probe", "multihop") else args.data
                acc.setdefault(src, []).append(ok)
                log.write(json.dumps({"arm": arm, "seed": args.seed, "set": j["set"], "item": j["item"].name,
                                      "completion": comp, "correct": ok}) + "\n")
            log.write(json.dumps({"arm": arm, "seed": args.seed, "wiki_nll": sum(nll) / len(nll)}) + "\n")
            log.flush()
        print(f"=== {arm}: " + "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in acc.items())
              + f"  wiki NLL {sum(nll) / len(nll):.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
