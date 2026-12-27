"""Synthetic single timelines. Unknown prefixes and local lower-order effects."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random

from .compiler import Machine, apply, known, width
from .design import Equations, Test, bit, design, increment, signature


@lru_cache(maxsize=None)
def library(k, d):
    return tuple(design(k, d))


def task(k, d, law, test, rng):
    """Return only a delayed transcript. Each path advances its own live history."""
    # An independent nuisance bit for each local lower-order monomial. The
    # unknown earlier events also modify lower orders and cannot change the top.
    rules = [rng.getrandbits(k**j) for j in range(d)] + [law]
    state = [1]+[0]*d
    for _ in range(32):
        increment(state, k, rng.randrange(k))
    transcript = []
    for fragment in test.fragments:
        for x in fragment:
            increment(state, k, x)
        action = rng.randrange(2)
        desired = sum(bit(u, v) for u, v in zip(state, rules)) % 2
        transcript.append((action, int(action == desired)))
    return transcript


def credit(transcript):
    return sum(a ^ (1-r) for a, r in transcript) % 2


def identify(k, ceiling, oracle, repetitions=4):
    """Candidate order is rejected when even one contrast fails to replicate."""
    calls = units = moves = 0
    rejected = []
    for degree in range(1, ceiling+1):
        eq = Equations()
        for test in library(k, degree):
            labels = []
            for _ in range(repetitions):
                labels.append(credit(oracle(test)))
                calls += 1
                units += len(test.fragments)
                moves += test.events
            if len(set(labels)) != 1:
                rejected.append((degree, test.direction, labels))
                break
            eq.add(test.direction, labels[0])
        else:
            return (degree, eq.solution()), (calls, units, moves, rejected)
    return None, (calls, units, moves, rejected)


def plan(k, d, budget, units):
    tests = [test for test in library(k, d) if len(test.fragments) <= budget]
    if not tests:
        tests = [Test(((),), 0)]
    schedule = []
    while units:
        test = tests[len(schedule) % len(tests)]
        if len(test.fragments) > units:
            test = tests[0]
        schedule.append(test)
        units -= len(test.fragments)
    return schedule


def absorb(eq, k, d, test, transcript):
    """Eliminate each task's private terms without seeing them.

    Applies equally to the designed paths and to *any* random sequence of
    probes. All row dependencies, including smaller subsets, are used.
    """
    current = [1]+[0]*d
    local = {}
    for fragment, (action, reward) in zip(test.fragments, transcript):
        for x in fragment:
            increment(current, k, x)
        low = sum(current[i] << width(k, i) for i in range(d))
        high, rhs = current[d], action ^ (1-reward)
        while low:
            j = low.bit_length()-1
            if j not in local:
                local[j] = low, high, rhs
                break
            a, b, c = local[j]
            low, high, rhs = low ^ a, high ^ b, rhs ^ c
        if not low:
            eq.add(high, rhs)


def matched(k, d, law, schedule, seed, style="planned"):
    rng = Random(seed)
    eq = Equations()
    for test in schedule:
        if style == "random":
            test = Test(tuple(tuple(rng.randrange(k) for _ in f) for f in test.fragments), 0)
        if style == "split":
            word = ()
            for f in test.fragments:
                word += f
                one = Test((word,), 0)
                absorb(eq, k, d, one, task(k, d, law, one, rng))
            continue
        observed = task(k, d, law, test, rng)
        absorb(eq, k, d, test, observed)
    return eq


def calibration(seeds=48):
    out = {}
    k = 3
    for d in (1, 2, 3, 4):
        totals = Counter()
        for seed in range(seeds):
            rng = Random(10000*d+seed)
            law = rng.getrandbits(k**d)
            (result, costs) = identify(k, 4, lambda test: task(k, d, law, test, rng))
            totals.update(order_correct=int(result is not None and result[0] == d),
                          law_correct=int(result == (d, law)), abstain=int(result is None),
                          jobs=costs[0], decisions=costs[1], events=costs[2])
        out[d] = dict(worlds=seeds, **totals)
    return out


def stream_check(k, d, law, stages, seed, length=2048):
    rng = Random(5000+seed)
    word = [rng.randrange(k) for _ in range(length)]
    state = signature(k, d, word)
    truth = bit(law, state[-1])
    machines = [Machine(k, d, eq) for eq in stages]
    outcome = []
    for m, eq in zip(machines, stages):
        value = m.run(word)
        y = m.answer(value)
        query = eq.alternatives(state[-1])
        if y is None:
            a, b = query
            assert bit(a ^ b, state[-1]) == 1
        else:
            assert y == query == truth
        outcome.append((int(y is not None), int(bit(eq.solution(), state[-1]) == truth),
                        m.size, m.executable_bits()))
    # Other jobs' feedback progressively restricts the program while this job
    # is live. The controller itself receives only the current chunk.
    migrated = machines[0].initial
    for start in range(0, length, 64):
        stage = min(len(machines)-1, start*len(machines)//length)
        m = machines[stage]
        if start and machines[last] is not m:
            migrated = apply(machines[last].migration_to(m), migrated)
        migrated = m.unpack(m.pack(m.run(word[start:start+64], migrated)))
        last = stage
    assert m.answer(migrated) == truth and migrated == m.run(word)
    assert known(k, d, law).run(word) == migrated
    return outcome


def compare(seeds=48):
    k, d = 3, 3
    budgets = (1, 2, 4, 8)
    units = sum(len(t.fragments) for t in library(k, d))
    totals = {b: Counter() for b in budgets}
    for seed in range(seeds):
        rng = Random(4000+seed)
        law = rng.getrandbits(k**d)
        stages = []
        for b in budgets:
            schedule = plan(k, d, b, units)
            tests = [t for t in library(k, d) if len(t.fragments) <= b]
            eq = matched(k, d, law, schedule, seed)
            random = matched(k, d, law, schedule, seed, "random")
            split = matched(k, d, law, schedule, seed, "split")
            assert len(eq.pivots) == len(tests)
            stages.append(eq)
            score = totals[b]
            score.update(jobs=len(schedule), decisions=units, events=sum(t.events for t in schedule),
                         rank=len(eq.pivots), random_rank=len(random.pivots),
                         split_rank=len(split.pivots),
                         split_events=sum(sum((len(t.fragments)-i)*len(f)
                                              for i, f in enumerate(t.fragments)) for t in schedule))
            # Retrospective audit. Earlier bits are revealed after termination.
            # This is not an online action under the main feedback contract.
            for test in library(k, d):
                obs = task(k, d, law, test, rng)
                pred = eq.alternatives(test.direction)
                if isinstance(pred, int):
                    answer = pred ^ credit(obs[:-1])
                    assert answer == credit(obs[-1:])
                    score.update(inherited_certified=1)
                else:
                    score.update(inherited_unresolved=1)
        for b, metrics in zip(budgets, stream_check(k, d, law, stages, seed)):
            totals[b].update(clean_certified=metrics[0], clean_zero_fill_correct=metrics[1],
                             controller_bits=metrics[2], program_bits=metrics[3])
    return dict(seeds=seeds, degrees=d, alphabet=k, length=2048,
                by_cap={key: dict(row) for key, row in totals.items()})


def stress(seed=28, seeds=48):
    # Negatives: a single wrong receipt flips its aggregate. With no personal
    # variation, a smaller model may look consistent. Never reuse these for fit.
    k, d = 3, 3
    reports = Counter()
    for i in range(seeds):
        rng = Random(seed+i)
        law = rng.getrandbits(k**d)
        def bad(test):
            out = task(k, d, law, test, rng)
            return [(a, r ^ int(rng.random() < .02)) for a, r in out]
        answer, _ = identify(k, 4, bad)
        reports["noise_abstain" if answer is None else
                "noise_correct" if answer == (d, law) else "noise_wrong"] += 1
        def same(test):
            return task(k, d, law, test, Random(123))
        answer, _ = identify(k, 4, same)
        reports["repeated_initial_wrong"] += int(answer != (d, law))
    return dict(worlds=seeds, **reports)


def study():
    return dict(calibration=calibration(), comparison=compare(), failures=stress())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    flags = parser.parse_args()
    data = json.dumps(study(), indent=2)+"\n"
    if flags.save:
        Path(__file__).with_name("results.json").write_text(data, encoding="utf-8")
    print(data, end="")
