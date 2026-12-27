"""Exact phase boundaries, batched simulation, and a fresh SQLite stream."""

import json
from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path

from .certificate import certify
from .discover import run
from .plan import orders
from .laws import diameter, propagation, quality
from .transfer import benchmark, correct, invent


def curves():
    gaps = []
    for h in (1, 2, 4, 6, 8, 16, 32):
        cells = {"h": h}
        for name in ("decision", "rare"):
            tv, info = quality(propagation(4, F(1, 5), h, name))
            cells[name] = {"tv": float(tv), "posterior_second_moment": float(info)}
        cells["info_ratio"] = cells["rare"]["posterior_second_moment"] / cells["decision"]["posterior_second_moment"]
        gaps.append(cells)
    return gaps


def main():
    import numpy as np

    check = certify()
    truth_table = invent(8, (0, 1), lambda t: tuple(correct(x, t) for x in range(8)))
    result = {
        "four_bit_certificate": check,
        "n4": [{"p": str(p), "tv": str(diameter(4, p)),
                "after_256": float(diameter(4, p)**256)}
               for p in (F(1, 5), F(1, 3), F(3, 8), F(2, 5), F(9, 20), F(1, 2))],
        "n4_p_one_fifth": curves(),
        "noiseless_reference": asdict(truth_table),
        "numpy": np.__version__,
        "aggregated_simulations": [benchmark(128, t) for t in
                                  (125000, 500000, 1000000, 2000000, 8000000, 32000000)],
        "confidence_level_per_run": 0.95,
        "with_abstention": [benchmark(128, t, seed=7134, delta=.05)
                            for t in (2_000_000, 8_000_000, 32_000_000)],
        "orders": {k: orders(k) for k in (2, 6, 12, 16)},
        "ordered_simulation": benchmark(128, 500_000, 12, seed=1275, designs=orders(6, return_rows=True)),
        "sqlite": run(),
    }
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for b in result["aggregated_simulations"]:
        print(b["per_projection"], b["results"])
    print(result["sqlite"])


if __name__ == "__main__":
    main()
