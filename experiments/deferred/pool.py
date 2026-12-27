"""Choose a real pending job using only sealed records and old terminal bits."""

import argparse
import json
from functools import reduce
from itertools import product
from operator import or_
from pathlib import Path
from random import Random

from .study import K, compress, packet, targets
from .summary import dot
from .synthesis import Trial, archive, covered, equation, fit, predict, solve_mask


def responses(past, pending, width):
    """Enumerate only one request's possible answer columns for this gate."""
    left = (1 << (1 << width))-1
    outputs = set()
    survivors = 0
    tables = 0
    while left:
        reset = (left & -left).bit_length()-1
        _, conflict = solve_mask(past, reset)
        if conflict:
            left &= ~covered(width, *conflict[:2])
            continue
        left &= ~(1 << reset)
        survivors += 1
        old_rows = [(equation(row, reset)[0], row[2]) for row in past]
        new_rows = [(j, equation(rec, reset)[0]) for j, rec in pending]
        for val in range(1 << width):
            if all(dot(val, v) == y for v, y in old_rows):
                tables += 1
                outputs.add(sum(dot(val, v) << j for j, v in new_rows))
    return outputs, survivors, tables


def profiles(data, pending):
    """Project all training-compatible programs, including cross-structure rivals."""
    k = data[0].record.widths[0]
    questions = sorted({t.request for t in data} | {q for _, q in pending})
    out = set()
    gates = structures = programs = 0
    for gate in [None, *range(1, 1 << k)]:
        width = k if gate is None else 2*k
        options = []
        resets = values = 1
        for q in questions:
            past = [archive(t, gate) for t in data if t.request == q]
            new = [(i, archive(Trial(r, q, 0, 1), gate))
                   for i, (r, t) in enumerate(pending) if t == q]
            cols, masks, tables = responses(past, new, width)
            if not cols:
                break
            resets *= masks
            values *= tables
            options.append(cols)
        else:
            gates += 1
            structures += resets
            programs += values
            out.update(map(sum, product(*options)))
    if not out:
        raise ValueError("no explanation in this controller family")
    return sorted(out), dict(gates=gates, structures=structures,
                             programs=programs, profiles=len(out))


def certainty(rows, n):
    """Mask of coordinates constant across nonempty projected alternatives."""
    return ((1 << n)-1) ^ reduce(or_, (row ^ rows[0] for row in rows), 0)


def branches(rows, n, j):
    return {label: certainty(values, n) for label in (0, 1)
            if (values := [r for r in rows if (r >> j) & 1 == label])}


def policy(rows, n, rng):
    ambiguous = [i for i in range(n) if not certainty(rows, n) & (1 << i)]
    if not ambiguous:
        return dict.fromkeys(("random", "first", "balanced", "guaranteed"), 0)
    def gain(i):
        return min(mask.bit_count()-1 for mask in branches(rows, n, i).values())
    def imbalance(i):
        return abs(len(rows)-2*sum((r >> i) & 1 for r in rows))
    return dict(random=rng.randrange(n), first=ambiguous[0],
                balanced=min(ambiguous, key=imbalance),
                guaranteed=max(ambiguous, key=gain))


def measure(seed, jobs=48, count=16):
    rng = Random(seed)
    code = [1 << x for x in range(K)]
    rng.shuffle(code)
    data = []
    for _ in range(jobs):
        row = packet(rng, 256)
        record, _ = compress([code[x] for x in row])
        q, act = rng.randrange(2), rng.randrange(2)
        data.append(Trial(record, q, act, int(targets(row)[q] == act)))
    pending, truths = [], []
    for _ in range(count):
        row = packet(rng, 1024+rng.randrange(2))
        record, _ = compress([code[x] for x in row])
        q = rng.randrange(2)
        pending.append((record, q))
        truths.append(targets(row)[q])
    del row, record
    # Neither the profiles nor the scheduling rule uses truths.
    rows, info = profiles(data, pending)
    choices = policy(rows, count, rng)
    base, _ = fit(data)
    original = [predict(base, r, q) for r, q in pending]
    scores = {}
    for name, j in choices.items():
        rec, q = pending[j]
        trial = Trial(rec, q, original[j], int(original[j] == truths[j]))
        updated, _ = fit([*data, trial]) if not trial.reward else (base, None)
        new = [predict(updated, r, q) if i != j else original[j]
               for i, (r, q) in enumerate(pending)]
        votes = branches(rows, count, j)
        forced = votes[trial.label] & ~(1 << j)
        # Evaluation only. The task generator belongs to the allowed family.
        assert all(not ((forced >> i) & 1) or a == b
                   for i, (a, b) in enumerate(zip(new, truths)))
        scores[name] = dict(index=j, worst=min(m.bit_count()-1 for m in votes.values()),
                            actual=forced.bit_count(), correct=sum(a == b for a, b in zip(new, truths)),
                            fixes=sum(a != y and b == y for a, b, y in zip(original, new, truths)),
                            breaks=sum(a == y and b != y for a, b, y in zip(original, new, truths)))
    assert sum(y << i for i, y in enumerate(truths)) in rows
    return dict(seed=seed, info=info, certain_before=certainty(rows, count).bit_count(),
                initial=sum(a == b for a, b in zip(original, truths)), scores=scores)


def study():
    rows = [measure(seed) for seed in range(200, 212)]
    return dict(initial=sum(r["initial"] for r in rows),
                totals={name: {m: sum(r["scores"][name][m] for r in rows)
                        for m in ("worst", "actual", "correct", "fixes", "breaks")}
                        for name in rows[0]["scores"]}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    flags = parser.parse_args()
    results = study()
    if flags.save:
        Path(__file__).with_suffix(".json").write_text(
            json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print(results["initial"], results["totals"])
