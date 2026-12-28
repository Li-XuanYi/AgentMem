"""Render the two-endpoint example and the exact seven-bit tradeoff."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .reentry import allocate, band

DARK, BLUE, TEAL = '#142c40', '#325ba1', '#00796b'
FAINT, DIM, AMBER = '#e0e8ed', '#435a6d', '#ae451e'


def main():
    root = Path(__file__).parent
    rows = json.loads((root / 'results' / 'reentry.json').read_text())['scores']['7']
    a, b = rows['construct'], rows['long']
    assert allocate(26, 128)[26:28] == [2, 3]
    assert [list(band(26, 2, v)) for v in (0, 1)] == [[13, 14], [12, 13]]
    assert [list(band(27, 3, v)) for v in (0, 1)] == [[13, 14, 15], [12, 13, 14]]
    fig, ax = plt.subplots(figsize=(12, 7.4))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 120), ylim=(0, 74))
    ax.axis('off')

    def txt(x, y, s, size=12, c=DARK, bold=False, align='left'):
        ax.text(x, y, s, ha=align, va='center', fontsize=size, color=c,
                weight='bold' if bold else 'normal')

    def line(points, color=FAINT, lw=1.1):
        ax.plot(*zip(*points), color=color, lw=lw, zorder=0)

    def tile(x, y, s, bg, color=DARK, w=7):
        ax.add_patch(FancyBboxPatch((x-w/2, y-2.35), w, 4.7,
                     boxstyle='round,pad=0.12,rounding_size=.65',
                     fc=bg, ec='none'))
        txt(x, y, s, 13, color, True, 'center')

    txt(5, 69.2, 'A wrong answer can tell the agent what to keep', 22, bold=True)
    txt(5, 64.9, 'CountRecallEasy    /    7 bits of live state    /    51 decisions per episode', 12, DIM)
    line([(5, 61.5), (115, 61.5)])
    txt(5, 57.5, 'After card 27', 15, bold=True)
    txt(5, 53.7, 'The two predictions for the count of ones are 13 and 14.', 11.5)
    txt(5, 50.4, 'A miss excludes both. Only 12 and 15 can matter next.', 11.5)
    for i, s in enumerate(('11', '12', '13', '14', '15', '16')):
        x = 9+i*8.2
        tile(x, 43.4, s, BLUE if i in (1, 4) else '#f0f3f5',
             'white' if i in (1, 4) else '#71818d')
        if i in (1, 4):
            line([(x, 41), (x, 39.3), (29.5, 39.3), (29.5, 37)], BLUE, 1.5)
    tile(29.5, 35.2, 'local code 0', '#e7effd', BLUE, w=20)
    txt(29.5, 30.7, 'Both counts have remainder 0 modulo 3.', 10.5, DIM, align='center')
    line([(60, 57), (60, 30)])
    txt(64, 57.5, 'When card 28 arrives', 15, bold=True)
    txt(64, 53.7, 'Its value selects which old counts are worth covering.', 11.5)
    txt(64, 50.4, 'Only one of the two endpoints is in each set.', 11.5)
    for y, v in [(43.4, 0), (35.2, 1)]:
        txt(64, y, f'Value {v}', 12, DARK, True)
        for i, count in enumerate(band(27, 3, v)):
            hot = count in (12, 15)
            tile(81+i*8.2, y, str(count), BLUE if hot else '#eaf0f3',
                 'white' if hot else DARK)
        txt(103, y, 'use 12' if v else 'use 15', 11.5, BLUE, True)
    txt(64, 30.7, 'Values shown are counts before card 28.', 10.5, DIM)
    line([(5, 27.4), (115, 27.4)])
    txt(5, 23.3, 'One budget, two objectives', 15, bold=True)
    txt(72, 22.9, 'Mean return', 11, DIM, True, 'center')
    txt(102, 22.9, 'Perfect episodes', 11, DIM, True, 'center')
    for y, label, row, best in [(17.5, 'Optimal for mean return', a, True),
                                (12.7, 'Earlier exchange controller', b, False)]:
        txt(5, y, label, 12)
        txt(72, y, f"{row['mean_return']:.6f}", 13,
            TEAL if best else DARK, best, 'center')
        txt(102, y, f"{100*row['perfect_rate']:.3f}%", 13,
            DARK if best else TEAL, not best, 'center')
    txt(5, 6.3, 'Exact population values for layered controllers. The optimal return fixes the perfect-episode rate at 0.478%.', 11, DIM)
    fig.savefig(root.parents[1] / 'docs' / 'research' / 'recovery' / 'reentry.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
