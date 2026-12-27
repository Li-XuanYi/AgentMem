"""A stronger control with advance knowledge of the five CSV roles."""

import argparse
import json
from itertools import permutations
from pathlib import Path
from random import Random

from .study import K, packet, targets


ROLES = tuple(permutations(range(K)))
ALL = (1 << len(ROLES))-1
MASKS = tuple(tuple(sum(1 << j for j, labels in enumerate(ROLES) if labels[role] == x)
                    for role in range(K)) for x in range(K))


def run_control(symbols):
    # Each bit position is one live hypothesis. Initial and updated states
    # require 360 bits. Store only two answers per hypothesis when closed.
    inside = state = flips = 0
    for x in symbols:
        quote, on, off, invert, _ = MASKS[x]
        enabled = ALL ^ inside
        state = ((state | (on & enabled)) & ~(off & enabled)) ^ (invert & enabled)
        flips ^= invert & enabled
        inside ^= quote
    return state | (flips << len(ROLES))


def experiment(seed):
    rng = Random(seed)
    code = list(range(K))
    rng.shuffle(code)
    valid = ALL
    for _ in range(128):
        row = packet(rng, 1024)
        outcomes = run_control(code[x] for x in row)
        q, action = rng.randrange(2), rng.randrange(2)
        feedback = int(targets(row)[q] == action)
        column = (outcomes >> (q*len(ROLES))) & ALL
        valid &= column if action ^ (1-feedback) else ALL ^ column
    assert valid
    keep = valid & -valid
    # Match the separate main and odd-length evaluation random states.
    odd_rng = Random()
    odd_rng.setstate(rng.getstate())
    fake = list(range(128))
    rng.shuffle(fake)

    def evaluate(source, n, length):
        hits = 0
        for _ in range(n):
            row = packet(source, length)
            out = run_control(code[x] for x in row)
            answers = tuple(int(bool(out & (keep << (q*len(ROLES))))) for q in range(2))
            hits += answers == targets(row)
        return hits

    return dict(seed=seed, remaining=valid.bit_count(), even=evaluate(rng, 32, 8192),
                odd=evaluate(odd_rng, 16, 8193))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    flags = parser.parse_args()
    report = [experiment(seed) for seed in (27, 28, 29)]
    if flags.save:
        Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n",
                                                       encoding="utf-8")
    print(report)
