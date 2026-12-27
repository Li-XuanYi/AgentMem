"""Measure executable questions on used checkpoints. Report every refusal."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from math import comb, factorial
from pathlib import Path

from .learner import induce
from .merit import cases
from .planner import compile_test, execute, extend, packing, reach, splits


def banks(machine, n):
    options = list(combinations(range(n), 2))
    edits, cover = extend(machine, n, [], options)
    chosen = [w for _, w in edits if w is not None]
    return edits, cover, chosen


def table(machine, n, words):
    return [reach(machine, machine.stream(n, w)) for w in words]


def schedule(machine, n, words, budget=1):
    tables = table(machine, n, words)
    return {q: compile_test(tables, n, q, budget) for q in splits(n)}


def analytical(machine, n):
    plans = {}
    for name, words in {
        "fresh": [()],
        "disjoint": [(0, 1), (2, 3), (4, 5)],
        "star": [(0, 1), (0, 2), (0, 3)],
        "triangle": [(0, 1), (1, 2), (2, 0)],
        "one_repeated": [(0, 0)],
    }.items():
        plans[name] = [sum(p is not None for p in schedule(machine, n, words, k).values())
                       for k in (1, 2)]
    return plans


def score_plans(job, ports, plans, truth, out):
    # Graders see the true answer only after the compiler has finished.
    for q, test in plans.items():
        out["questions"] += 1
        with job.branches(ports) as env:
            out["max_initial_db_bytes"] = max(out["max_initial_db_bytes"], sum(env.sizes))
            out["earlier_calls"] += sum(map(len, ports))
            out["earlier_non_target"] += sum(not truth & (1 << x) for w in ports for x in w)
            if test is None:
                out["refused"] += 1
                continue

            def feedback(i, word):
                out["scores"] += 1
                out["appended"] += len(word)
                out["new_non_target"] += sum(not truth & (1 << x) for x in word)
                return env.score(i, word)

            y = execute(test, feedback)
        out["correct" if y == int(bool(q & truth)) else "wrong"] += 1


def population(n):
    """Enumerate all unordered sets of three distinct two-value histories."""
    edges = list(combinations(range(n), 2))
    histogram = Counter()
    for group in combinations(edges, 3):
        masks = [sum(1 << x for x in edge) for edge in group]
        count = sum(any(q & e in (0, e) for e in masks) for q in splits(n))
        histogram[count] += 1
    return dict(histogram)


def evaluate(root, d, n=6):
    calibration = Counter()
    job = next(cases(root, d, 0, 3, calibration))
    machine = induce(job.reset_score)
    edits, cover, chosen = banks(machine, n)
    # The ordered menu of available prefixes is unrelated to the test target.
    offers = [(0, 1), (2, 3), (4, 5), (1, 2), (2, 0), (0, 3), (2, 4)]
    retained, hole = packing(table(machine, n, offers), n)
    planned = ([offers[i] for i in retained] if retained is not None else offers[:3])
    scenarios = {
        "fresh": ([()], 1),
        "coverage": (planned, 1),
        "recent": (offers[-3:], 1),
        "max_distinct": ([(0, 1), (2, 3), (4, 5)], 1),
        "max_distinct_two": ([(0, 1), (2, 3), (4, 5)], 2),
    }
    if cover is not None:
        scenarios["generated"] = ([chosen[j] for j in cover], 1)
    plans = {name: schedule(machine, n, ports, k) for name, (ports, k) in scenarios.items()}
    counts = {name: Counter() for name in scenarios}
    actual = Counter()
    archive_scores = {key: Counter() for key in ("last", "first", "selected")}
    costs = Counter()
    evaluation = Counter()
    long = Counter()
    for seed in (1, 2):
        for j, case in enumerate(cases(root, d, seed, n, evaluation)):
            actual["jobs"] += 1
            truth = sum(case.reset_score((i,)) << i for i in range(n))
            if truth.bit_count() != 1:
                raise ValueError("outside the one-target model")
            actual["singleton_grader_checks"] += n
            actual["distinct_logged"] += len(set(case.logged))
            # A diagnostic pool of archived proposals, not the original episodes.
            trial = list(dict.fromkeys(case.logged))
            for length in sorted({1, len(trial)}):
                state = machine.stream(n, trial[:length])
                pred = int(bool(machine.answer(state) & truth))
                actual["pool_checks"] += 1
                actual["pool_correct"] += int(pred == case.reset_score(trial[:length]))
            # Avoid padded candidates in this diagnostic. When the menu is
            # constant there is no nontrivial question to ask.
            count = len(trial)
            actual["menu_"+str(count)] += 1
            if count > 1:
                port = tuple(trial.index(v) for v in case.logged)
                # Select a single checkpoint based on its reachable questions.
                checkpoints = [port[:i] for i in range(1, len(port)+1)]
                tests = [schedule(machine, count, [u]) for u in checkpoints]
                best = max(range(len(tests)), key=lambda i: sum(x is not None for x in tests[i].values()))
                local_truth = sum(1 << k for k, v in enumerate(trial) if truth & (1 << v))
                if local_truth.bit_count() != 1:
                    raise ValueError("the archive omitted the target")
                for strategy, slot in (("last", -1), ("first", 0), ("selected", best)):
                    out = archive_scores[strategy]
                    for q, plan in tests[slot].items():
                        out["questions"] += 1
                        if plan is None:
                            out["refused"] += 1
                            continue
                        with case.branches([tuple(trial[v] for v in checkpoints[slot])]) as env:
                            def score(i, word):
                                out["appended"] += len(word)
                                return env.score(i, tuple(trial[v] for v in word))
                            answer = execute(plan, score)
                        out["correct" if answer == int(bool(q & local_truth)) else "wrong"] += 1
            rng = random.Random((seed*100+j)*97)
            for length in (17, 257):
                word = [rng.randrange(n) for _ in range(length)]
                word[0] = j % n
                for mode in ("random", "one_distractor"):
                    if mode == "one_distractor":
                        word = [j % n]*length
                    q = (0,)*n
                    for a in word:
                        q = machine.advance(q, a)
                        # Round-trip every boundary. No growing action array in the writer.
                        q = tuple(bytes(q))
                    pred = int(bool(machine.answer(q) & truth))
                    long["boundaries"] += length
                    long["trials"] += 1
                    long["correct"] += int(pred == case.reset_score(word))
                    long["successes"] += pred
            case.counter = costs
            for name, (ports, _) in scenarios.items():
                score_plans(case, ports, plans[name], truth, counts[name])
    return dict(machine=asdict(machine), calibration=dict(calibration),
                cross_checks=dict(actual), archive_tests=archive_scores,
                long=dict(long), grader_cost=dict(evaluation),
                generated=edits, offered=offers, chosen_indices=retained, missing=hole,
                coverage=analytical(machine, n), heldout={k: dict(v) for k, v in counts.items()},
                used_branches_cost=dict(costs),
                machine_bytes=len(json.dumps(asdict(machine), separators=(",", ":")).encode()),
                selected_port_bytes=len(planned)*n)


def run(root):
    return dict(domains={d: evaluate(root, d) for d in ("d1", "d2", "d3")},
                triple_coverage=population(6),
                incidence_bits={n: dict(port_permutation=(factorial(n)-1).bit_length(),
                                        full_pair_stream=(comb(n, 2)**n-1).bit_length())
                                for n in (3, 5, 7, 9)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merit", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().merit), sort_keys=True, indent=2))
