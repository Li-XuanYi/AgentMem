"""Delayed comparisons learn updates first. Absolute actions are calibrated later."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

from . import cookies
from .induce import calibrate, discover, fold, minimize
from .trial import Twins, check_operators, environment, fresh


def evaluate(world, rows, labels, cases):
    states = Counter()
    good = bad = abstain = complete = 0
    for word in cases:
        state = 0
        for start in range(0, len(word), 32):
            state = fold(rows, word[start:start+32], state)
            # Serialize the record only. No episode-specific update to rows.
            state = int.from_bytes(state.to_bytes(((len(rows)-1).bit_length()+7)//8,
                                                  "little"), "little")
        y = world.answers[fold(world.transitions, word, world.initial)]
        states[state] += 1
        complete += int(labels[state] == y)
        for pred, true in zip(labels[state], y):
            abstain += int(pred is None)
            good += int(pred == true)
            bad += int(pred is not None and pred != true)
    return dict(streams=sum(states.values()), joint=complete, correct=good,
                wrong=bad, abstain=abstain, distinct_states=len(states))


def main_case(kind, seed, pooled=True, derive=True, accelerated=True):
    world = environment(kind, seed)
    r = 24 if kind == "residue" else 512
    oracle = Twins(world, seed+1000, accelerated=accelerated)
    rows, reps, evidence, proofs = discover(world.k, oracle, r, 32, pooled, derive)
    ok, delta = check_operators(world, rows, reps, oracle.depth)
    out = dict(kind=kind, seed=seed, pool=pooled, derive=derive,
               measurements=oracle.accounts(), comparisons=len(evidence),
               repeats=r, effects=len(rows), longest=max(map(len, reps)),
               proofs=len(proofs), exact=ok, separation=delta)
    if not ok:
        return out
    answers, jobs = calibrate(rows, world.q, fresh(world, rows, seed+2000, 1024, 128))
    run, labels, mapping = minimize(rows, answers)
    if kind == "jar":
        cases = map(world.encode, cookies.streams())
        rare = [world.encode([3]*1024)]  # rejected cookies only
    else:
        rng = Random(seed+3000)
        cases = [rng.choices(range(world.k), k=1024) for _ in range(256)]
        rare = [[e]*1024 for e in range(world.k)]
    bits = (len(run)-1).bit_length()
    readout_bits = 1 + int(any(None in row for row in labels))
    out.update(calibration=dict(jobs=jobs, events=jobs*128,
                               missing=sum(row.count(None) for row in answers)),
               deployment=dict(states=len(run), record_bits=bits,
                               rule_bits=len(run)*(world.k*bits+world.q*readout_bits)),
               held_out=evaluate(world, run, labels, cases), adverse=evaluate(world, run, labels, rare))
    if seed == 29000 and pooled and derive and accelerated:
        out["learned"] = dict(updates=run, actions=labels, from_effect=mapping,
                              representatives=reps, example_derivation=proofs[:1])
    return out


def control(kind, variant, seed):
    world = environment(kind, seed)
    unmatched = variant == "unmatched"
    oracle = Twins(world, seed+1000, unmatched=unmatched, noise=0.02 if variant == "noise" else 0.)
    try:
        rows, reps, _, _ = discover(world.k, oracle, 24, 8)
    except OverflowError:
        return "capacity"
    return "correct" if check_operators(world, rows, reps, oracle.depth)[0] else "wrong"


def three_state_search(seed):
    """Independent prior-rich rival, paid three-state workspace from trial one.

    Try all balanced assignments, two independent terminal mismatches are not
    required: one mismatch eliminates the currently tested assignment.
    """
    world = environment("residue", seed)
    rng = Random(seed+4100)
    jobs = 0
    for zero in combinations(range(6), 2):
        for one in combinations([j for j in range(6) if j not in zero], 2):
            candidate = tuple(0 if i in zero else 1 if i in one else 2 for i in range(6))
            for _ in range(32):
                old = state = 0
                for x in rng.choices(range(6), k=128):
                    old = world.transitions[old][x]
                    state = (state+candidate[x]) % 3
                q = rng.randrange(3)
                jobs += 1
                if (state == q) != world.answers[old][q]:
                    break
            else:
                return dict(jobs=jobs, found=candidate == tuple(i % 3 for i in world.decoding))
    raise AssertionError("correct balanced program missing")


def study():
    seeds = range(29000, 29008)
    main = [main_case(name, seed) for name in ("residue", "jar") for seed in seeds]
    reference = [main_case(kind, 29000, pooled, derive)
                 for kind in ("residue", "jar") for pooled, derive in
                 ((False, False), (True, False), (False, True))]
    raw = [main_case("residue", seed, accelerated=False) for seed in seeds]
    controls = {x: Counter(control("residue", x, seed) for seed in range(29000, 29032))
                for x in ("matched", "unmatched", "noise")}
    return dict(primary=main, ablations=reference, unaccelerated=raw,
                controls=controls, three_state_prior=[three_state_search(seed) for seed in seeds])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_name("results.json").write_text(report, encoding="utf-8")
    print(report, end="")
