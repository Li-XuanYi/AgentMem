"""Mechanical preservation checks. No benchmark or agent performance claim."""

from itertools import chain, combinations
import json
from random import Random
from pathlib import Path

from .basis import Event, bound, compact, read, saturate
from .stream import size


def subsets(values, b):
    return chain.from_iterable(combinations(values, i) for i in range(b + 1))


def run():
    report = []
    for b in range(3):
        n, sources = 6, range(9)
        rng = Random(109)
        full = [Event(i, rng.choice("abc"), rng.randrange(1, 63),
                      tuple(rng.sample(sources, 2))) for i in range(4096)]
        basis, peak = [], 0
        for i in range(0, len(full), 16):
            basis = compact(basis + full[i:i + 16], n, b)
            peak = max(peak, len(basis))
        assert compact(full, n, b) == basis
        recent = full[-len(basis):]
        errors, missed, probes = 0, 0, 0
        for filt in subsets("abc", 3):
            if not filt:
                continue
            for i, j in combinations(range(n), 2):
                for cut in subsets(sources, b):
                    args = filt, i, j, cut
                    answer = read(full, *args)
                    errors += int(read(basis, *args) != answer)
                    missed += int(read(recent, *args) != answer)
                    probes += 1
        hard = saturate(n, 2, b)
        assert compact(hard, n, b) == hard and len(hard) == bound(n, 2, b)
        report.append(dict(budget=b, events=len(full), compressions=256, queries=probes,
                           peak=peak, final=len(basis), bound=3 * bound(n, 2, b),
                           single_channel_tight=len(hard), errors=errors, recent_errors=missed,
                           bytes_basis=size(basis), bytes_recent=size(recent), bytes_full=size(full)))
    return report


if __name__ == "__main__":
    Path(__file__).with_name("stress.json").write_text(
        json.dumps(run(), indent=2) + "\n", encoding="utf8")
