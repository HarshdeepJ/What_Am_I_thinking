"""Static plots of the model's 'thinking' from make_slices.py and run_feasibility.py output.

  thinking_<cond>.png   per riddle: rank of the bridge concept and of the answer
                        at the answer position, layer by layer (rank 1 = top of
                        the lens's list = what the model is 'thinking' most).
  filler_map.png        per riddle: where across the filler dots, and at which
                        layers, the bridge concept shows up.

Usage: python plot_thinking.py --model 8b
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT
from matplotlib.colors import LinearSegmentedColormap, LogNorm

BRIDGE, ANSWER = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb", "#fcfcfb"]
)  # dark = rank 1 (strong), light = low rank (absent)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 10, "axes.spines.top": False,
    "axes.spines.right": False,
})

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--items", type=int, default=5, help="riddles to draw (first N)")
args = ap.parse_args()

slice_dir = ROOT / "results" / "slices" / args.model
traj = json.loads((slice_dir / "trajectories.json").read_text())
keep = list(dict.fromkeys(t["item"] for t in traj))[: args.items]
traj = [t for t in traj if t["item"] in keep]
trials = [json.loads(l) for l in open(ROOT / "results" / "feasibility" / f"{args.model}.jsonl")]
correct = {(t["item"], t["cond"]): t for t in trials if t["kind"] == "trial"}


def rank_axis(ax):
    ax.set_yscale("log")
    ax.set_ylim(150000, 0.8)  # inverted: rank 1 at the top
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_yticklabels(["1", "10", "100", "1k", "10k", "100k"])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.axhspan(0.8, 10, color="#cde2fb", alpha=0.35, linewidth=0)  # "top 10" band


for cond in sorted({t["cond"] for t in traj}):
    rows = [t for t in traj if t["cond"] == cond]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.35, top=0.78)
    for ax, t in zip(np.atleast_1d(axes), rows):
        rank_axis(ax)
        ax.plot(t["layers"], t["bridge_jlens"], color=BRIDGE, linewidth=2)
        ax.plot(t["layers"], t["answer_jlens"], color=ANSWER, linewidth=2)
        # Direct labels at the line ends.
        ax.annotate(t["bridge"], (t["layers"][-1], t["bridge_jlens"][-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK2, va="center", fontsize=9, annotation_clip=False)
        ax.annotate(t["answer"], (t["layers"][-1], t["answer_jlens"][-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK2, va="center", fontsize=9, annotation_clip=False)
        trial = correct.get((t["item"], cond))
        verdict = ""
        if trial:
            verdict = f"\nsaid {trial['completion'].strip().rstrip('.')!r} " + ("(right)" if trial["correct"] else "(wrong)")
        ax.set_title(f"{t['bridge']} -> {t['answer']}{verdict}", loc="left")
        ax.set_xlim(0, t["layers"][-1] + 1)
        ax.set_xlabel("layer (early -> late)")
    np.atleast_1d(axes)[0].set_ylabel("rank in the lens's word list\n(1 = top thought)")
    fig.legend(
        handles=[plt.Line2D([], [], color=BRIDGE, lw=2), plt.Line2D([], [], color=ANSWER, lw=2)],
        labels=["hidden middle step (bridge)", "final answer"], loc="upper left",
        ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.02),
    )
    fig.suptitle(f"Llama {args.model.upper()}: what it is 'thinking' at the answer position [{cond}]",
                 x=0.01, y=1.1, ha="left", fontsize=12)
    fig.savefig(slice_dir / f"thinking_{cond}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# Where in the filler the bridge concept appears: position x layer heatmap.
fill = [t for t in trials if t["kind"] == "trial" and t["cond"] == "filler16" and t["item"] in keep]
if fill:
    fig, axes = plt.subplots(1, len(fill), figsize=(3.2 * len(fill), 3.6), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), fill):
        ranks = np.array(t["true_jlens"], dtype=float).clip(min=1)  # [layers, positions]
        im = ax.imshow(ranks, aspect="auto", origin="lower", cmap=BLUES,
                       norm=LogNorm(vmin=1, vmax=1e5), interpolation="nearest")
        n = ranks.shape[1]
        ax.set_xticks([0, n - 1], ["dot 1", "Answer:"], fontsize=8)
        ax.set_xlabel("position (filler dots -> answer)", fontsize=8)
        bridge = next(r["bridge"] for r in traj if r["item"] == t["item"]) if traj else t["item"]
        ax.set_title(f"{bridge}", loc="left")
    np.atleast_1d(axes)[0].set_ylabel("layer (early -> late)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("rank of the bridge concept (dark = top thought)")
    cb.ax.invert_yaxis()
    fig.suptitle(f"Llama {args.model.upper()}: the hidden middle step across 16 filler dots",
                 x=0.01, ha="left", fontsize=12)
    fig.savefig(slice_dir / "filler_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

print(f"Wrote plots to {slice_dir}")
