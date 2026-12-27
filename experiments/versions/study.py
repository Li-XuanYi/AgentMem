"""Separate a trace census, a local sandbox replay and a randomization study."""

import argparse
import json
from math import ceil, log2
from pathlib import Path
from random import Random
from statistics import mean, stdev

from experiments.latebind.paths import pack, words
from . import calendar
from .probe import compile_tests, design, evaluate, moments, settle, tail
from .spectrum import benchmark


def local_coins(binding, history, proposal, p, rng):
    # Simulator of a public table; this table is NOT counted as a single bit.
    seen = {proposal}
    for text in history:
        for source in (binding.first, binding.second):
            hit = source.read(words(text))
            if hit:
                seen.add(hit[1])
    return {v: rng.random() < p for v in sorted(seen)}


def randomized(binding, fit, seed, shuffle=False):
    tests = compile_tests([binding.first], [binding.second])
    # In this corpus each bound role occurs once. A proposal may be a third value.
    rowsets = [design(2), design(2), design(3)]
    rng = Random(seed)
    labels = [x[-1] for x in fit]
    if shuffle:
        Random(seed+10000).shuffle(labels)
    total = [0.]*4
    opened = peak = table = 0
    for (history, query, proposal, _), y in zip(fit, labels):
        arm = rng.randrange(3)
        rows = rowsets[arm]
        point, = rng.choices(rows, weights=[r.mass for r in rows])
        bits = local_coins(binding, history, proposal, point.p, rng)
        table = max(table, len(pack(bits)))
        allowed, size = evaluate(binding, tests[arm], history, query, proposal, bits.get)
        peak = max(peak, size)
        opened += allowed
        estimate = settle(arm, point, y if allowed else None)
        total = [x+z for x, z in zip(total, estimate)]
    # Reward for agreement and correct action +1, incorrect action -1, skip 0.
    delta = total[0]-total[1]-total[2]+total[3]
    return delta/len(fit), int(delta > 0), opened, peak, table


def calibration(binding, fit, repeats=256):
    tests = compile_tests([binding.first], [binding.second])
    truth = [0]*4
    for history, query, a, y in fit:
        hits = [evaluate(binding, group, history, query, a, lambda x: x == a)[0]
                for group in tests]
        old, new, both = hits
        if both != (old and new):
            raise ValueError("union test failed")
        truth[0 if y else 2] += new and not old
        truth[1 if y else 3] += old and not new
    report = dict(cases=len(fit), exact_counts=truth, replicates=repeats,
                  binding_bytes=len(pack(binding.record())), trial_types=7,
                  choice_bits=ceil(log2(7)))
    for name, shuffled in (("observed", False), ("shuffled", True)):
        rows = [randomized(binding, fit, i, shuffled) for i in range(repeats)]
        delta, choices, opened, peak, table = zip(*rows)
        report[name] = dict(mean_delta=round(mean(delta), 6), sd=round(stdev(delta), 6),
                            choose_update=sum(choices), mean_revealed=mean(opened),
                            packed_peak=max(peak), coin_map_peak=max(table))
    # This uses a vote over resamplings of the SAME logged outcomes.
    return report, int(report["observed"]["choose_update"] > repeats//2)


def numbers():
    out = {}
    for n in (2, 3, 5, 8):
        rows = design(n)
        out[n] = dict(max_bias_bound=round(tail(rows), 10),
                      second=round(moments(rows, 1)[1], 6),
                      pass_if_two=round(sum(r.mass*r.p**2 for r in rows), 8))
    return dict(agreement=out, worst_ratios={n: benchmark(n) for n in (2, 4, 8, 16, 32, 64)})


def run(root):
    binding, plan, fit = calendar.train(root)
    result, pick = calibration(binding, fit)
    return dict(design=numbers(), discovery=plan, calibration=result,
                pick=pick, traces=calendar.audit(root, binding, pick))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merit", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save and args.merit is None:
        parser.error("--save needs --merit")
    result = run(args.merit) if args.merit else numbers()
    output = json.dumps(result, indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_name("results.json").write_text(output, encoding="utf8")
    print(output, end="")
