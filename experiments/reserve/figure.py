"""Render public counts only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    audit = json.loads((here/"results/shared.json").read_bytes())
    archive = json.loads((here/"results/archive16384.json").read_bytes())
    counts = sorted([v for row in audit["folds"] for v in row["multiplicities"]], reverse=True)
    assert len(counts) == 17 and sum(counts) == 158
    navy, teal, red, grid = "#173450", "#087A70", "#B74928", "#DFE6EB"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": navy,
                         "axes.labelcolor": navy, "xtick.color": navy, "ytick.color": navy})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.7, 4.15), gridspec_kw={"width_ratios": [1.17, 1]})
    fig.subplots_adjust(left=.067, right=.977, top=.755, bottom=.185, wspace=.25)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid)
    for ax, title, sub in (
        (left, "A   158 changes, 17 questions", "How often a refill changes each question’s outcome"),
        (right, "B   Fewer complete retrievals", "Change after learning from replacements, by dialogue")):
        ax.text(0, 1.21, title, size=13, weight="bold", transform=ax.transAxes, ha="left")
        ax.text(0, 1.09, sub, transform=ax.transAxes, size=10, ha="left")
    x = np.arange(1, len(counts)+1)
    left.bar(x, counts, color=navy, width=.72)
    for j, val in zip(x, counts):
        left.text(j, val+.6, str(val), ha="center", fontsize=9)
    left.set(xticks=[1, 5, 9, 13, 17], ylim=(0, 25), yticks=range(0, 26, 5),
             xlabel="Affected questions, ordered by frequency")
    diff = [row["repairs"]-row["harms"] for row in archive["folds"]]
    xs = np.arange(1, 11)
    right.bar(xs, diff, color=[teal if d > 0 else red for d in diff], width=.61)
    right.axhline(0, color=navy, linewidth=.8)
    for j, val in zip(xs, diff):
        right.text(j, val+(1.45 if val > 0 else -1.6), f"{val:+}", ha="center", va="center", size=9)
    right.set(xticks=xs, xlabel="Held-out dialogue", ylim=(-26, 7), yticks=[-20, -15, -10, -5, 0, 5])
    right.text(.04, .10, "249 → 211 complete questions", transform=right.transAxes,
               weight="bold", size=10, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    fig.savefig(here.parents[1]/"docs/research/reserve/refill.png", dpi=155)


if __name__ == "__main__":
    main()
