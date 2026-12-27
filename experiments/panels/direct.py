"""Small foreground run: generate every flag, action, noisy outcome and update."""

import json
import random
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from .laws import panel, propagation
from .transfer import correct, fit_column, invent, sign


def draw(c, path, row, length, source, coins):
    """The end-of-job learner receives only a weight and the signed outcome."""
    x = source.randrange(8)
    marker = c.write(int(sign(row, x) > 0), coins)
    for _ in range(1, length):
        marker = c.write(c.read(marker), coins)
    action = 1 if source.getrandbits(1) else -1
    answer = correct(x, path)
    if source.randrange(8) == 0:
        answer *= -1
    signed = action if action == answer else -action
    return marker.bit_count(), signed


def run(mode, jobs=45000, h=3, seed=213):
    source = random.Random(seed)
    coins = random.Random(seed+1)
    c = panel(4, F(1, 5), mode)
    rows = propagation(4, F(1, 5), h, mode)
    asked = []

    def measure(path):
        records = []
        for r in range(1, 8):
            counts = [[0, 0] for _ in range(5)]
            for _ in range(jobs):
                w, y = draw(c, path, r, h, source, coins)
                counts[w][int(y > 0)] += 1
            records.append(counts)
        asked.append(path)
        return fit_column(rows, records)

    try:
        fitted = invent(8, (0, 1), measure, limit=5)
    except (ValueError, OverflowError):
        fitted = None
    hits = sum((fitted.run(x, t) if fitted else -1) == correct(x, t)
               for t in product((0, 1), repeat=7) for x in range(8))
    return dict(mode=mode, seed=seed, jobs=len(asked)*7*jobs, stages=h, queries=asked,
                correct=hits, total=1024, states=len(fitted.next_state) if fitted else None)


if __name__ == "__main__":
    data = [run(mode) for mode in ("decision", "rare")]
    Path(__file__).with_name("direct.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(data)
