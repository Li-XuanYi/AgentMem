"""Rebuild the paper figure from the native population and recorded solutions."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from . import game
from .core import indices

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "docs/research/obligations/handoff.png"
INK, GREY, TEAL, GOLD = "#152d40", "#435e71", "#007971", "#bb521c"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "font.size": 11,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
    with (ROOT / "results/bounds.csv").open(encoding="utf8") as src:
        bounds = list(csv.DictReader(src))
    rows, _, _, _, blocks = game.cut(game.baseline()[1], 7)
    fig = plt.figure(figsize=(12, 6.1), facecolor="white")
    fig.text(.038, .92, "A   Two safe moves reveal nothing", weight="bold", fontsize=15)
    fig.text(.038, .86, "Replies from cells still required after move 7", color=GREY)
    for j, i in enumerate((0, 9, 17)):
        x0 = .038 + .155*j
        ax = fig.add_axes([x0, .48, .137, .28])
        ax.set(xlim=(0, 4), ylim=(4, 0))
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_title("History " + "ABC"[j], fontsize=11, pad=8)
        row = rows[next(indices(blocks[i]))]
        for a in range(16):
            y, x = divmod(a, 4)
            common = a in (4, 9)
            ax.add_patch(Rectangle((x, y), 1, 1, fc=TEAL if common else
                                   "#dce9ef" if a in row else "#f3f5f7", ec="white", lw=1.6))
            if a in row:
                ax.text(x+.5, y+.5, str(row[a]), ha="center", va="center", weight="bold",
                        fontsize=13, color="white" if common else INK)
    fig.text(.038, .405, "Cells 4 and 9 are required in all three histories.", color=TEAL, weight="bold")
    fig.text(.038, .354, "They always return 0 and 1, respectively.", color=GREY)
    fig.text(.038, .255, "Pair", color=GREY)
    fig.text(.151, .255, "Distinguishing cell", color=GREY)
    fig.text(.342, .255, "Replies", color=GREY)
    for j, (pair, a, replies) in enumerate((("A and B", 7, "0 or 1"), ("A and C", 11, "2 or 1"),
                                           ("B and C", 3, "0 or 1"))):
        for x, name in zip((.038, .151, .342), (pair, str(a), replies)):
            fig.text(x, .193-.054*j, name, color=INK)
    fig.add_artist(Line2D([.496, .496], [.06, .95], color="#d5dfe7", lw=1))
    fig.text(.53, .92, "B   Messages needed to preserve all wins", weight="bold", fontsize=15)
    fig.text(.53, .86, "One handoff per run, with a shared decoder at each cut", color=GREY)
    for j, name in enumerate(("registered", "optimum")):
        data = [r for r in bounds if r["prefix"] == name]
        ax = fig.add_axes([.573, .526-.385*j, .392, .235])
        ax.set_title(("Registered planner  ·  95 wins", "Success-optimal planner  ·  102 wins")[j],
                     loc="left", fontsize=11, pad=8)
        ax.set(xlim=(.7, 13.3), ylim=(0, 40), xticks=list(range(1, 14)), yticks=[0, 8, 20, 30, 40])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="y", color="#dae2e8", lw=.8)
        ax.axhline(8, ls="--", color=GREY, lw=1.2)
        for col, color, title, marker in (("fixed", GOLD, "Keep order", "s"),
                                           ("adaptive", TEAL, "Reorder", "o")):
            ax.plot(range(1, 14), [int(row[col]) for row in data], marker=marker,
                    color=color, label=title, lw=2.2, markersize=4.5)
        if j:
            ax.set_xlabel("Handoff after action", labelpad=6, fontsize=10)
            ax.legend(frameon=False, loc="upper right", fontsize=9, borderaxespad=0)
        else:
            ax.text(12.8, 11.1, "3 bits", ha="right", color=GREY, fontsize=9)
    fig.savefig(OUT, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
