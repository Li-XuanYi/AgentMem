"""Synthetic check for issues 6 and 7. No retail API or private data."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random

REGIMES = ("direct", "cross", "independent")
# Index the four input pairs by a+2*b. Complementing the stored bit just
# permutes the reader. Keep one representative with value zero at input 00.
WRITERS = tuple(range(0, 16, 2))
A, B, XOR = 10, 12, 6


def label(pair, i):
    return (pair >> i) & 1


def worlds(regime):
    if regime not in REGIMES:
        raise ValueError(regime)
    for pair, target, live, accessible in product(range(4), range(2), range(2), range(2)):
        direct = (target == accessible) == bool(live)
        if regime == "independent" or (regime == "direct") == direct:
            yield pair, target, live, accessible


def observe(writer, world):
    # Consume the old values, seal one bit, then reveal the request and catalog.
    pair, target, live, accessible = world
    record = label(writer, pair)
    cell = target + 2*live + 4*accessible + 8*record
    # These two evaluator outputs are not part of a deployed record. Only a
    # lookup can reveal 'old'. Only the evaluator ever sees the target label.
    return cell, label(pair, accessible), live & label(pair, target)


def act(mode, old):
    # Two constant actions and two policies that actually need the lookup.
    return mode if mode < 2 else old ^ (mode-2)


def observations(writer, cases):
    for case in cases:
        yield observe(writer, case)


def counts(rows):
    table = [[0]*4 for _ in range(16)]
    for cell, old, y in rows:
        table[cell][old*2+y] += 1
    return table


def errors(row, mode):
    return sum(n for j, n in enumerate(row) if act(mode, j//2) != j % 2)


def fit(writer, rows, unit=0):
    # Ties favor fewer calls, then the smaller command. An empty cell skips.
    total = calls = program = 0
    for i, row in enumerate(counts(rows)):
        def policy_key(mode):
            calls = int(mode >= 2)*sum(row)
            return 10*errors(row, mode)+unit*calls, calls, mode
        loss, queries, mode = min(policy_key(j) for j in range(4))
        total += loss
        calls += queries
        program |= mode << (2*i)
    return (total if unit else total//10), calls, writer | (program << 4)


def step(code, world):
    cell, old, truth = observe(code & 15, world)
    mode = (code >> (4+2*cell)) & 3
    return act(mode, old if mode >= 2 else None), int(mode >= 2), truth, cell


def fixed(writer, gate=True):
    """Store one item, nothing or parity. Skip when the requested proof is absent."""
    code = writer
    for cell in range(16):
        target, live, accessible, record = (label(cell, j) for j in range(4))
        mode = 0
        if live or not gate:
            if (writer == A and target == 0) or (writer == B and target == 1):
                mode = record
            elif target == accessible:
                mode = 2
            elif writer == XOR:
                mode = 2 + record
        code |= mode << (4+2*cell)
    return code


def training(rows, seed, n):
    """Only the evaluator samples worlds. The learner gets actual chosen actions and rewards."""
    rng = Random(seed)
    shuffle = Random(seed+200000)
    normal, scrambled = [], []
    for writer in WRITERS:
        seen = []
        # This pool belongs to the offline shuffle control, never to deployment.
        pools = [[], []]
        for _ in range(n):
            cell, old, y = observe(writer, rng.choice(rows))
            action = rng.randrange(2)
            reward = int(action == y)
            seen.append((cell, old, action, reward))
            pools[action].append(reward)
        for pool in pools:
            shuffle.shuffle(pool)
        normal.append(fit(writer, ((cell, old, a ^ (1-r)) for cell, old, a, r in seen)))
        scrambled.append(fit(writer, ((cell, old, a ^ (1-pools[a].pop()))
                                      for cell, old, a, _ in seen)))
    return min(normal)[2], min(scrambled)[2]


def score(code, cases, force_read=False, full=False):
    # A call is redundant here if the population-optimal reader in the same
    # cell can match the best lookup accuracy without looking anything up.
    table = counts(observations(code & 15, cases))
    redundant = [min(errors(row, j) for j in (0, 1)) <= min(errors(row, j) for j in (2, 3))
                 for row in table]
    reference = fixed(B)
    out = Counter({k: 0 for k in ("cases", "success", "false_execute", "miss", "calls",
                                 "redundant", "repaired", "regressed")})
    for case in cases:
        action, calls, target, cell = step(code, case)
        if full:
            # Two retained bits. Deliberately outside the one-bit comparison.
            pair, index, live, _ = case
            action, calls = label(pair, index) & live, 0
        calls = int(force_read or calls)
        old = step(reference, case)[0]
        out.update(cases=1, success=int(action == target), false_execute=int(action > target),
                   miss=int(action < target), calls=calls, redundant=calls*int(redundant[cell]),
                   repaired=int(old != target and action == target),
                   regressed=int(old == target and action != target))
    return out


def retrofit(train, destination):
    # Post-hoc. Freeze each writer chosen by the optimal source policy.
    # Grant an offline decoder full destination labels, never change the old bit.
    options = [fit(w, observations(w, train)) for w in WRITERS]
    best = min(options)[:2]
    costs = {}
    for loss, calls, code in options:
        if (loss, calls) == best:
            w = code & 15
            ideal = fit(w, observations(w, destination))[2]
            costs[str(w)] = score(ideal, destination)
    return costs


def overlap():
    # Post-hoc sensitivity analysis. Same 32 possible cases in both
    # environments. Integer weights hold the marginal coverage at 1/2.
    direct, cross = list(worlds("direct")), list(worlds("cross"))
    out = {}
    for eighths in (1, 7):
        cases = direct*(8-eighths) + cross*eighths
        options = [fit(w, observations(w, cases), unit=1) for w in WRITERS]
        win = min(options)[:2]
        out[str(eighths)] = dict(weighted_cases=len(cases),
                                 optimal_writers=[code & 15 for loss, calls, code in options
                                                  if (loss, calls) == win],
                                 outcomes={str(code & 15): score(code, cases)
                                           for _, _, code in options})
    return out


def report(seeds=48, n=128):
    supports = {r: list(worlds(r)) for r in REGIMES}
    result = {}
    for r, cases in supports.items():
        baseline = {k: score(fixed(w, gate), cases) for k, w, gate in (
            ("no_memory", 0, True), ("ledger_A", A, True), ("recent_B", B, True),
            ("parity", XOR, True), ("parity_ignore_scope", XOR, False))}
        baseline["always_verify"] = score(fixed(XOR), cases, force_read=True)
        baseline["full_history"] = score(0, cases, full=True)
        options = [fit(w, observations(w, cases)) for w in WRITERS]
        best = min(options)
        groups = {"learned": [], "shuffled": []}
        for i in range(seeds):
            for name, code in zip(groups, training(cases, 67000+i, n)):
                groups[name].append(code)
        trained = {}
        for name, codes in groups.items():
            tests = {}
            for destination, support in supports.items():
                acc = Counter()
                for code in codes:
                    acc.update(score(code, support))
                tests[destination] = dict(acc)
            refits = {}
            for target, support in supports.items():
                acc = Counter()
                for code in codes:
                    w = code & 15
                    acc.update(score(fit(w, observations(w, support))[2], support))
                refits[target] = dict(acc)
            trained[name] = dict(selected=Counter(str(c & 15) for c in codes),
                                 evaluations=tests, posthoc_refit=refits)
        result[r] = dict(support=len(cases), fixed=baseline, oracle=dict(errors=best[0],
                         calls=best[1], optimal_writers=[x[2] & 15 for x in options
                                                        if x[:2] == best[:2]]),
                         runs=trained, posthoc_refit={k: retrofit(cases, v) for k, v in supports.items()})
    return dict(seeds=seeds, per_writer=n, training_tasks_per_run=n*len(WRITERS),
                deployment=dict(record_bits=1, writer_bits=4, reader_bits=32), regimes=result, posthoc_overlap=overlap())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    result = json.dumps(report(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_name("results.json").write_text(result, encoding="utf-8")
    print(result, end="")
