"""Summarise written_cost.py output for both models: accuracy by written steps,
written cost C(model, k), and which intermediates reach the J-space.

Only chains where BOTH models answer every single hop correctly (C3) count.

Usage: python analyze_written_cost.py
"""

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT
from scipy.stats import binomtest

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="", help="results file suffix, e.g. _new")
args = ap.parse_args()
TAU = 0.8
MODELS = ["8b", "3b"]
C = {"8b": "#2a78d6", "3b": "#eb6834"}
INK2, GRID, SURF = "#52514e", "#e4e3df", "#fcfcfb"

recs = {m: [json.loads(l) for l in open(ROOT / "results" / "written_cost" / f"{m}{args.tag}.jsonl")] for m in MODELS}
hops = {m: {r["item"]: all(r["hops_correct"]) for r in recs[m] if r["kind"] == "hops"} for m in MODELS}
fam = {r["item"]: r["family"] for r in recs["8b"] if r["kind"] == "hops"}
FAMS = sorted(set(fam.values()))
ok = sorted(i for i in hops["8b"] if hops["8b"][i] and hops["3b"].get(i))
print("chains passing hop competence in both models:",
      {f: sum(fam[i] == f for i in ok) for f in FAMS},
      "| of", {f: sum(v == f for v in fam.values()) for f in FAMS})
print("hop competence alone: 8B", sum(hops["8b"].values()), "3B", sum(hops["3b"].values()))

T = {m: {(r["item"], r["k"], r["b"], r["mode"]): r for r in recs[m] if r["kind"] == "trial"} for m in MODELS}
okset = set(ok)


def acc(m, f, k, b, mode):
    rs = [T[m][(i, k, b, mode)] for i in ok if fam[i] == f and (i, k, b, mode) in T[m]]
    return np.mean([r["correct"] for r in rs]) if rs else np.nan, rs


print(f"\n{'family':10s} k  b mode       " + "  ".join(f"{m.upper():>6s}" for m in MODELS) + "   tokens written (8B/3B)")
table = defaultdict(dict)
for f in FAMS:
    for k in (2, 3):
        for b in range(k):
            for mode in (["none"] if b == 0 else ["prefilled", "generated"]):
                vals, toks = [], []
                for m in MODELS:
                    a, rs = acc(m, f, k, b, mode)
                    vals.append(a); toks.append(np.mean([r["written_tokens"] for r in rs]) if rs else 0)
                    table[(f, k, mode if b else "none")][(m, b)] = a
                print(f"{f:10s} {k}  {b} {mode:10s} " + "  ".join(f"{v:6.0%}" for v in vals)
                      + f"   {toks[0]:.1f} / {toks[1]:.1f}")

BUDGETS = sorted({r["b"] for r in recs["8b"] if r.get("mode") == "budget"})
print(f"\nFree reasoning cut off after N tokens (accuracy; mean tokens actually written):")
budget = defaultdict(dict)
for f in FAMS:
    for k in (2, 3):
        cells = []
        for m in MODELS:
            pts = [(0, table[(f, k, "none")][(m, 0)], 0.0)]
            for n in BUDGETS:
                a_, rs = acc(m, f, k, n, "budget")
                pts.append((n, a_, np.mean([r["written_tokens"] for r in rs])))
            budget[(f, k)][m] = pts
            cells.append(" ".join(f"{n}:{a_:.0%}({t:.0f})" for n, a_, t in pts))
        print(f"  {f:10s} k={k}\n    8B {cells[0]}\n    3B {cells[1]}")
print(f"\nToken cost = smallest budget N with accuracy >= {TAU:.0%}:")
for (f, k), d in budget.items():
    row = []
    for m in MODELS:
        n = next((n for n, a_, _ in d[m] if a_ >= TAU), None)
        row.append("not reached" if n is None else f"{n} tokens")
    print(f"  {f:10s} k={k}: 8B {row[0]:12s} 3B {row[1]}")

print(f"\nWritten cost C(model, k) = fewest written steps with accuracy >= {TAU:.0%}")
for f in FAMS:
    for k in (2, 3):
        for mode in ("prefilled", "generated"):
            row = []
            for m in MODELS:
                c = next((b for b in range(k) if table[(f, k, "none" if b == 0 else mode)].get((m, b), 0) >= TAU), None)
                row.append("not reached" if c is None else f"{c} step{'s' if c != 1 else ''}")
            print(f"  {f:10s} k={k} {mode:9s}: 8B {row[0]:12s} 3B {row[1]}")

print("\nPaired 8B vs 3B at b = 0 (chains correct for one model only):")
for f in FAMS:
    for k in (2, 3):
        o8 = sum(T["8b"][(i, k, 0, "none")]["correct"] and not T["3b"][(i, k, 0, "none")]["correct"] for i in ok if fam[i] == f)
        o3 = sum(T["3b"][(i, k, 0, "none")]["correct"] and not T["8b"][(i, k, 0, "none")]["correct"] for i in ok if fam[i] == f)
        p = binomtest(o8, o8 + o3).pvalue if o8 + o3 else 1
        print(f"  {f:10s} k={k}: 8B-only {o8}, 3B-only {o3}, p={p:.3f}")

print("\nJ-space at the answer position (share in band top-10), k = 3:")
for f in FAMS:
    for b, mode in ((0, "none"), (1, "prefilled")):
        parts = []
        for m in MODELS:
            rs = [T[m][(i, 3, b, mode)] for i in ok if fam[i] == f]
            share = {c: np.mean([0 < r["band_min_rank"][c] <= 10 for r in rs]) for c in ("z1", "z2", "y")}
            parts.append(f"{m.upper()} z1 {share['z1']:.0%} z2 {share['z2']:.0%} y {share['y']:.0%}")
        print(f"  {f:10s} b={b} {mode:9s}: " + " | ".join(parts))

# Plot: accuracy vs written steps, per family and k.
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, axes = plt.subplots(1, 2 * len(FAMS), figsize=(3.5 * 2 * len(FAMS), 3.6), sharey=True)
fig.subplots_adjust(top=0.75, wspace=0.12)
for ax, (f, k) in zip(axes, [(f, k) for f in FAMS for k in (2, 3)]):
    for m in MODELS:
        for mode, ls in (("prefilled", "-"), ("generated", "--")):
            ys = [table[(f, k, "none")][(m, 0)]] + [table[(f, k, mode)][(m, b)] for b in range(1, k)]
            ax.plot(range(k), ys, ls, color=C[m], lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
    ax.axhline(TAU, color=GRID, lw=1.5, zorder=0)
    ax.text(k - 1, TAU + 0.02, f"τ = {TAU:.0%}", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(k)); ax.set_xlabel("written steps b")
    ax.set_ylim(0, 1.05); ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    n = sum(fam[i] == f for i in ok)
    ax.set_title(f"{f}, {k} steps (n = {n})", loc="left")
axes[0].set_ylabel("accuracy")
handles = [plt.Line2D([], [], color=C["8b"], lw=2), plt.Line2D([], [], color=C["3b"], lw=2),
           plt.Line2D([], [], color=INK2, lw=2, ls="-"), plt.Line2D([], [], color=INK2, lw=2, ls="--")]
fig.legend(handles, ["Llama 8B", "Llama 3B", "steps supplied (prefilled)", "steps written by the model"],
           loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.0, 0.98))
fig.suptitle("How many written steps does each model need?", x=0.01, y=1.06, ha="left", fontsize=12)
out = ROOT / "results" / "written_cost" / f"accuracy_vs_steps{args.tag}.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nWrote {out}")

fig, axes = plt.subplots(1, 2 * len(FAMS), figsize=(3.5 * 2 * len(FAMS), 3.6), sharey=True)
fig.subplots_adjust(top=0.75, wspace=0.12)
for ax, (f, k) in zip(axes, [(f, k) for f in FAMS for k in (2, 3)]):
    for m in MODELS:
        pts = budget[(f, k)][m]
        ax.plot([t for _, _, t in pts], [a_ for _, a_, _ in pts], color=C[m], lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
    ax.axhline(TAU, color=GRID, lw=1.5, zorder=0)
    ax.set_xscale("symlog", linthresh=8); ax.set_xticks([0, 8, 16, 32, 64, 128], ["0", "8", "16", "32", "64", "128"])
    ax.set_xlabel("tokens of reasoning written (mean)")
    ax.set_ylim(0, 1.05); ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(f"{f}, {k} steps", loc="left")
axes[0].set_ylabel("accuracy")
fig.legend([plt.Line2D([], [], color=C["8b"], lw=2), plt.Line2D([], [], color=C["3b"], lw=2)],
           ["Llama 8B", "Llama 3B"], loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 0.98))
fig.suptitle("Accuracy vs written tokens (free reasoning, cut off at a budget)", x=0.01, y=1.06, ha="left", fontsize=12)
out2 = ROOT / "results" / "written_cost" / f"accuracy_vs_tokens{args.tag}.png"
fig.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Wrote {out2}")
