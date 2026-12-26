"""Orientation budgets given the exact unsigned trigger table, with no pilot cost."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom

from agentmem.relay import Port
from lab import channel, execute, strength


ALPHA = .8
TARGET = .95
JOBS = 2001  # odd for both 667 triples and 2,001 single-job observations
OUTPUT = Path(__file__).resolve().parents[2] / ".aris" / "budget.json"


def stopping_port(schedule, direction, slots):
    """Stream the address through a saturating counter. No orientation input."""
    m = len(schedule)
    width = min(m, slots)
    layers, signs = [], []
    for depth in range(m.bit_length() - 1):
        size = min(width, 1 << depth)
        layers.append(tuple((min(width-1, 2*i), min(width-1, 2*i+1))
                            for i in range(size)))
        signs.append((0,) * size)
    for t in range(m):
        layers.append(tuple((i, i) for i in range(width)))
        signs.append(tuple(int(direction[i]) if schedule[i] == t else 0
                           for i in range(width)))
    return Port(tuple(layers), tuple(signs))


def success(count, bias):
    """Exact binomial survival function for a strict majority, evaluated numerically."""
    assert count > 0 and count % 2
    return float(binom.sf(count // 2, count, (1 + bias) / 2))


@lru_cache(None)
def budget(signal, cost):
    # One regime per observation. Its known polarity is removed before voting.
    bias = signal ** cost
    low, high = -1, 1
    while success(2*high + 1, bias) < TARGET:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if success(2*mid + 1, bias) >= TARGET:
            high = mid
        else:
            low = mid
    count = 2*high + 1
    previous = success(count-2, bias) if count > 1 else .5
    achieved = success(count, bias)
    assert previous < TARGET <= achieved
    assert JOBS % cost == 0
    return dict(vote_mean=bias, jobs_per_vote=cost, votes95=count, jobs95=cost*count,
                success_two_fewer=previous, success_at_threshold=achieved,
                success_fixed_jobs=success(JOBS // cost, bias))


def check_stream(f, port, signal, orientation, rng, count=32768):
    """Independent batches of actual fresh jobs for the two receipt formats."""
    coin = rng.choice([-1, 1], count)
    single = float(np.mean(coin * execute(f, port, coin, rng)))
    u, v = rng.choice([-1, 1], (2, count))
    polarity = np.where(np.arange(count) % 2, 1, -1)
    triple = float(np.mean(polarity * execute(f, port, u, rng)
                           * execute(f, port, v, rng)
                           * execute(f, port, polarity*u*v, rng)))
    # Each vote is bounded by one. This is a smoke check, not a power estimate.
    assert abs(single - orientation*signal) < 6 / np.sqrt(count)
    assert abs(triple - orientation*signal**3) < 6 / np.sqrt(count)
    return dict(orientation=orientation, votes_per_format=count,
                retained_coin_mean=single, triple_mean=triple)


def run():
    rows = []
    rng = np.random.default_rng(8131)
    for m in (2, 4, 8, 16):
        # Reproduce lab.channel's local table once, then hide the global flip.
        seed = 812 + m
        table = np.random.default_rng(seed)
        schedule = table.permutation(m)
        direction = table.choice([-1., 1.], m)
        response = channel(m, seed, ALPHA)
        for slots in range(1, m + 2):
            port = stopping_port(schedule, direction, slots)
            signal = ALPHA * min(m, slots) / m
            actual = strength(response, port)
            assert abs(actual - signal) < 1e-12
            assert max(map(len, port.writer)) == min(m, slots)
            row = dict(m=m, states=slots, signal=signal, integrated_signal=actual,
                       triple=budget(signal, 3), retained_coin=budget(signal, 1),
                       fixed_time=budget(ALPHA/m, 3), full_table=budget(ALPHA, 3))
            if m <= 4 and slots <= m:
                row["streams"] = [check_stream(flip * response, port, signal, flip, rng)
                                  for flip in (-1, 1)]
            rows.append(row)
    return dict(alpha=ALPHA, target=TARGET, fixed_jobs=JOBS, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="create .aris/budget.json once")
    args = parser.parse_args()
    data = json.dumps(run(), indent=2, allow_nan=False)
    if args.save:
        OUTPUT.parent.mkdir(exist_ok=True)
        with OUTPUT.open("x", encoding="utf-8") as handle:
            handle.write(data + "\n")
    else:
        print(data)
