"""Render two native witnesses and the full fresh cross-tabulation."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .report import OUT, load, shared

INK, MUTED, SOFT = '#12263a', '#54677a', '#dbe4e9'
TEAL, RUST, BLUE = '#007d72', '#ae421f', '#3858a1'


def main():
    rows = {r['seed']: r for r in load('fresh_bounds')}
    a, b = rows[581715], rows[580226]
    assert shared(a) == 21 and a['lo'] == a['hi'] == 1 and a['expert'] == 'tie'
    assert b['expert'] == 'flip' and b['hi'] == 0
    assert a['bounds']['J']['times'] == [51, 51]
    assert b['bounds']['J']['times'] == [7, 25]
    assert [a['bounds'][k]['lb'] for k in 'FS'] == [49, 51]
    data = load('summary')['fresh']['all']
    fig, ax = plt.subplots(figsize=(12, 7.4))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 120), ylim=(0, 74))
    ax.axis('off')

    def text(x, y, s, size=12, color=INK, bold=False, align='left'):
        ax.text(x, y, s, fontsize=size, color=color, va='center', ha=align,
                fontweight='bold' if bold else 'regular')

    def line(points, color=SOFT, width=1):
        ax.plot(*zip(*points), lw=width, color=color, solid_capstyle='round')

    def dot(x, y, color):
        ax.scatter([x], [y], color=color, s=66, edgecolor='white', lw=1.3, zorder=3)

    text(5, 69, 'When does forgetting cost a step?', 23, bold=True)
    text(5, 64.7, 'Two histories end at the same physical state. Only one has already met an obligation.', 13, MUTED)
    line([(5, 61.4), (115, 61.4)])
    line([(60, 59), (60, 29)])
    text(5, 57.6, 'A    Skipping wins in both histories', 13, RUST, True)
    text(64, 57.6, 'B    The better choice flips', 13, TEAL, True)
    text(5, 53.8, 'Seed 581715    /    All four rollouts succeed', 11, MUTED)
    text(64, 53.8, 'Seed 580226    /    Skipping can time out', 11, MUTED)
    line([(7, 44), (26, 44)], INK, 3)
    for y, t, c in [(48, '49', TEAL), (40, '51', BLUE)]:
        line([(26, 44), (32, y), (46, y)], c, 3)
        dot(46, y, c)
        text(48, y, t, 13, c, True)
    dot(7, 44, INK)
    dot(26, 44, INK)
    text(7, 47, '21 shared moves', 10, MUTED)
    text(5, 34.9, 'Separate plans average 50 steps.', 12)
    text(5, 31.2, 'Forgetting costs 1 extra step.', 13, RUST, True)
    line([(66, 44), (80, 44)], INK, 3)
    line([(80, 44), (108, 44)], BLUE, 3)
    for x, c in [(66, INK), (80, TEAL), (108, BLUE)]:
        dot(x, 44, c)
    text(80, 47.5, '7', 13, TEAL, True, 'center')
    text(108, 47.5, '25', 13, BLUE, True, 'center')
    text(80, 40.5, 'First task ends', 10, MUTED, align='center')
    text(64, 34.9, 'One route achieves both shortest times.', 12)
    text(64, 31.2, 'Forgetting costs 0 extra steps.', 13, TEAL, True)
    line([(5, 27.5), (115, 27.5)])
    text(5, 23.9, f"All {data['n']} matched pairs", 14, bold=True)
    text(5, 20.3, 'Cost of persistent erasure', 11, MUTED)
    for x, t, col in [(50, 'Positive', RUST), (75, 'Zero', TEAL), (101, 'Unresolved', MUTED)]:
        text(x, 21.5, t, 12, col, True, 'center')
    for y, t, counts in [(16, 'Expert preference flips', data['expert']['flip']),
                         (12, 'No preference flip', data['expert']['tie']),
                         (8, 'Zero one-decision cost', data['one_decision']['zero'])]:
        text(5, y, t, 12)
        for x, k in zip((50, 75, 101), ('positive', 'zero', 'unknown')):
            text(x, y, str(counts.get(k, 0)), 13, INK, True, 'center')
    text(5, 3.1, 'BabyAI-GoToSeq  /  6,144 seeds  /  Lines show example optimal paths, not to scale. The last row overlaps the first two.', 9.5, MUTED)
    out = OUT.parents[2] / 'docs' / 'research' / 'continuation' / 'audit.png'
    fig.savefig(out, dpi=155, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
