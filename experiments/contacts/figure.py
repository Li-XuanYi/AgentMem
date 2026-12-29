"""Only the published block comparisons are needed to reproduce this chart."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    report = json.loads((here/"results/blocks.json").read_text(encoding="utf8"))
    colors = ["#184165", "#10776C"]
    text = "#17354C"
    names = [("consensus", "Fewest failed checks"), ("two", "Allow two failed checks"),
             ("event", "Allow one suspect event")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.6), sharey=True)
    fig.subplots_adjust(left=.22, right=.965, bottom=.18, top=.72, wspace=.15)
    for i, (ax, tag, title) in enumerate(zip(axes, ["clean", "damaged"],
                                          ["A    Clean histories", "B    One reversed handoff"])):
        ax.text(0, 1.25, title, transform=ax.transAxes, color=text, weight="bold", size=14)
        ax.text(0, 1.08, "Unique correct rule sets out of 124 blocks", transform=ax.transAxes,
                color=text, size=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 136)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_yticks([2, 1, 0], [n for _, n in names], fontsize=11)
        ax.tick_params(length=0, colors=text, pad=8)
        ax.grid(axis="x", color="#E1E8EB")
        for y, (key, _) in zip([2, 1, 0], names):
            count = report[tag]["methods"][key]["exact"]
            ax.barh(y, count, height=.61, color=colors[int(key == "event")])
            ax.text(count+2, y, str(count), color=text, va="center", weight="bold", fontsize=11)
    fig.savefig(here.parents[1]/"docs/research/contacts/blocks.png", dpi=150)


if __name__ == "__main__":
    main()
