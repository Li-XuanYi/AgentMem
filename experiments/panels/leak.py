"""What remains of an exclusive event after independent full-support refreshes?"""

import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

from .laws import laws, quality
from .plan import Test, evaluate


def programs(delta, n=4, p=F(1, 5)):
    if not 0 <= delta <= 1 or not 0 < p < F(1, n-1):
        raise ValueError("invalid sparse or leakage setting")
    rows = laws(n, p)
    noise = [comb(n, i)*p**i*(1-p)**(n-i) for i in range(n+1)]
    a, b = rows = tuple(tuple((1-delta)*x+delta*y for x, y in zip(row, noise))
                        for row in rows)
    yes = tuple(i for i in range(n+1) if b[i] > a[i])
    return (Test(rows, yes, sum(b[i]-a[i] for i in yes)),
            Test(rows, (2,), b[2]-a[2]))


def compare(delta, h):
    regular, tiny = programs(delta)
    # i comparison steps, then h-i weight-two comparisons. The terminal
    # observer always receives the entire last panel, so its test is unused.
    data = [quality(evaluate([regular]*i + [tiny]*(h-i)))[1] for i in range(h)]
    winner = data.index(max(data))
    return dict(h=h, weight_two_only_ratio=float(data[0]/data[-1]),
                best_ratio=float(data[winner]/data[-1]),
                weight_two_suffix=h-1-winner)


def run():
    return {str(delta): [compare(delta, h) for h in (2, 4, 6, 8, 12, 16, 24)]
            for delta in (F(0), F(1, 10000), F(1, 100), F(1, 10))}


if __name__ == "__main__":
    output = run()
    Path(__file__).with_name("leak.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(output["1/100"])
