"""Enumerate all equivalence relations on eight records. Offline diagnostics."""

from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json

from .archive import synthesize, same_fibers, symmetric, trits


def partitions(n):
    if n == 1:
        yield (0,)
    else:
        for p in partitions(n-1):
            for v in range(max(p)+2):
                yield p+(v,)


def study():
    rows = {}
    coords = [trits(i, 3) for i in range(64)]
    terms = [f for f, _ in symmetric(3)]
    for keys in partitions(8):
        k = 1+max(keys)
        responses = tuple(int(i == j) for i, j in product(keys, repeat=2))
        b = synthesize(3, responses)
        feasible = same_fibers(coords, responses)
        old = any(same_fibers(f, responses) for f in terms)
        # Direct independent check: simultaneous mask translations of both blocks.
        invariant = all(responses[x*8+y] == responses[x ^ y] for x, y in product(range(8), repeat=2))
        if k >= 3:
            assert (b.mode == "tight") == invariant
        assert (b.mode != "two") == feasible
        stats = rows.setdefault(k, Counter())
        stats.update(total=1, old_archive_sufficient=int(old), feasible_one=int(feasible),
                     impossible_one=int(not feasible), difference_invariant=int(invariant),
                     exact_rank=int(b.mode == "tight"))
    assert sum(row["total"] for row in rows.values()) == 4140
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
