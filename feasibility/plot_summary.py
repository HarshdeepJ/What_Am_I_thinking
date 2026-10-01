"""Summary plots over all riddles in trajectories.json (from make_slices.py).

  summary_top10.png   share of riddles whose bridge concept / answer is in the
                      lens's top 10 at the answer position, layer by layer.
  summary_order.png   for each riddle, the layer where the bridge peaks vs the
                      layer where the answer peaks: does step 1 come first?

Usage: python plot_summary.py --model 8b
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT

BRIDGE, ANSWER = "#2a78d6", "#eb6834"  # same style as plot_thinking.py
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 10, "axes.spines.top": False,
    "axes.spines.right": False,
})

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--k", type=int, default=10)
args = ap.parse_args()

slice_dir = ROOT / "results" / "slices" / args.model
traj = [t for t in json.loads((slice_dir / "trajectories.json").read_text())
        if min(t["bridge_jlens"]) > 0 and min(t["answer_jlens"]) > 0]
conds = sorted({t["cond"] for t in traj}, key=["none", "filler16", "filler32", "written"].index)

# 1. Share in top k, per layer.
fig, axes = plt.subplots(1, len(conds), figsize=(4.6 * len(conds), 3.6), sharey=True)
fig.subplots_adjust(top=0.78, wspace=0.12)
for ax, cond in zip(np.atleast_1d(axes), conds):
    rows = [t for t in traj if t["cond"] == cond]
    layers = rows[0]["layers"]
    for key, color, label in (("bridge", BRIDGE, "middle step"), ("answer", ANSWER, "answer")):
        r = np.array([t[f"{key}_jlens"] for t in rows])
        share = (r <= args.k).mean(0)
        ax.plot(layers, share, color=color, linewidth=2)
        peak = int(share.argmax())
        ax.text(0.02, 0.93 if key == "bridge" else 0.85, f"{label} peaks: {share[peak]:.0%} at layer {layers[peak]}",
                transform=ax.transAxes, color=INK2, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("layer (early -> late)")
    ax.set_title(f"{cond}  (n = {len(rows)} riddles)", loc="left")
np.atleast_1d(axes)[0].set_ylabel(f"riddles with the word\nin the lens's top {args.k}")
fig.legend(handles=[plt.Line2D([], [], color=BRIDGE, lw=2), plt.Line2D([], [], color=ANSWER, lw=2)],
           labels=["hidden middle step (bridge)", "final answer"], loc="upper left", ncol=2,
           frameon=False, bbox_to_anchor=(0.0, 1.02))
fig.suptitle(f"Llama {args.model.upper()}: when the middle step and the answer show up, at the answer position",
             x=0.01, y=1.1, ha="left", fontsize=12)
fig.savefig(slice_dir / "summary_top10.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 2. Peak-layer order: bridge peak vs answer peak (no-filler condition).
rows = [t for t in traj if t["cond"] == "none"]
b = np.array([t["layers"][int(np.argmin(t["bridge_jlens"]))] for t in rows])
a = np.array([t["layers"][int(np.argmin(t["answer_jlens"]))] for t in rows])
rng = np.random.default_rng(0)
jit = lambda x: x + rng.uniform(-0.3, 0.3, len(x))
fig, ax = plt.subplots(figsize=(4.8, 4.4))
lo, hi = 0, rows[0]["layers"][-1] + 1
ax.plot([lo, hi], [lo, hi], color=GRID, linewidth=1.5, zorder=0)
ax.scatter(jit(b), jit(a), s=36, color=BRIDGE, edgecolor="#fcfcfb", linewidth=1.5, zorder=2)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("layer where the middle step peaks")
ax.set_ylabel("layer where the answer peaks")
ax.text(hi - 0.5, lo + 1, f"answer after middle step: {(a > b).mean():.0%}\nsame layer: {(a == b).mean():.0%}\n"
        f"answer first: {(a < b).mean():.0%}", ha="right", va="bottom", color=INK2, fontsize=8)
ax.set_title(f"Llama {args.model.upper()}: does step 1 come before step 2?\n"
             f"(n = {len(rows)} riddles, no filler; above the line = answer later)", loc="left")
fig.savefig(slice_dir / "summary_order.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Wrote summary plots to {slice_dir}")
