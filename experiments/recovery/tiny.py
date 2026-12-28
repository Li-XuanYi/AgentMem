"""Independent finite-deck oracles. Run with python -m experiments.recovery.tiny."""
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .machine import improve, initialize, pack, solve_cell, totals
from .widths import ceiling, schedules


def decks(n):
    """Include the last observation, which receives no answer."""
    return [tuple(int(t in ones) for t in range(2*n))
            for ones in combinations(range(2*n), n)]


def replay(graph, values, force=False):
    """Use local graph indices and direct prefix counts, independent of pack/DP."""
    z = 0
    hits = []
    for t, layer in enumerate(graph):
        answer, right, wrong = layer[z][values[t]]
        hits.append(answer == sum(values[:t+1]))
        z = right if force or hits[-1] else wrong
    return hits


def check_scores(n, graph, words):
    raw = [layer.tolist() for layer in graph]
    traces = [replay(raw, values) for values in words]
    by_step = list(map(sum, zip(*traces)))
    stats = totals(n, graph)
    assert sum(by_step) == stats["correct"]
    assert sum(map(all, traces)) == stats["perfect"]
    return by_step


def episode(table, values, queries):
    counts = [0, 0]
    code = 0
    hits = []
    for v, q in zip(values[:-1], queries):
        counts[v] += 1
        base = (2*code + v)*4
        hit = table[base+q] == counts[q]
        code = table[base + (2 if hit else 3)]
        hits.append(hit)
    return hits


def check_tables(graph, bits, words):
    normal, forced = [bytes(x for state in pack(graph, bits, force)
                            for row in state for x in row) for force in (False, True)]
    assert len(normal) == len(forced) == 8 * (1 << bits)
    raw = [layer.tolist() for layer in graph]
    changed = forced_correct = 0
    first = Counter()
    for values in words:
        a, b = replay(raw, values), replay(raw, values, True)
        changed += a != b
        forced_correct += sum(b)
        for queries in words:
            actual = episode(normal, values, queries)
            always = episode(forced, values, queries)
            assert actual == a and always == b
            error = actual.index(False)+1 if False in actual else 0
            assert error == (always.index(False)+1 if False in always else 0)
            first[error] += 1
    assert changed > 0  # At least one failure branch changes a later answer.
    return dict(pairs=len(words)**2, bytes_per_table=len(normal),
                first_error_step_zero_if_perfect=dict(sorted(first.items())),
                values_with_changed_hits=changed, forced_correct=forced_correct)


def check_modulo(n, words):
    # Count possible answers separately for each observed color using actual strings.
    hist = [[Counter(sum(d[:t+1]) for d in words if d[t] == v) for v in (0, 1)]
            for t in range(2*n-1)]
    scores = []
    for w in range(1, n+2):
        widths = [min(w, len({sum(d[:t]) for d in words})) for t in range(2*n-1)]
        bound = [sum(count for counter in row for _, count in counter.most_common(w))
                 for row in hist]
        assert ceiling(n, widths) == sum(bound)
        assert check_scores(n, initialize(n, widths), words) == bound
        scores.append(sum(bound))
    return scores


def brute_options(mass, ways, future, feedback, v):
    options = {}
    width = len(future)
    for a, r, b in product(range(len(ways)), range(width), range(width)):
        if not feedback and r != b:
            continue
        total = hits = 0
        for x, weight in enumerate(mass):
            y = x+v
            if y >= len(ways) or not ways[y]:
                continue
            hits += weight * ways[y] * (a == y)
            total += weight * future[r if a == y else b][y]
        options[a, r, b] = (total+hits, hits)
    return options


def check_backups(n):
    """Enumerate all (answer, success, failure) triples for arbitrary suffix scores."""
    rng = np.random.default_rng(1646+n)
    calls = tested = ties = 0
    for feedback, width, _ in product((True, False), range(1, 5), range(24)):
        mass = rng.integers(0, 5, n+1)
        ways = rng.integers(0, 6, n+1)
        future = rng.integers(0, 40, (width, n+1))
        row, score, immediate = solve_cell(mass, future, ways, feedback)
        expected = now = old_now = 0
        old = np.empty_like(row)
        for v in (0, 1):
            options = brute_options(mass.tolist(), ways.tolist(), future.tolist(), feedback, v)
            tested += len(options)
            best, present = options[tuple(row[v])]
            assert best == max(value for value, _ in options.values())
            expected += best
            now += present
            # Pick the last maximizing triple to exercise preservation of equal optima.
            alt = max(k for k, (value, _) in options.items() if value == best)
            old[v] = alt
            old_now += options[alt][1]
            ties += int(alt != tuple(row[v]))
        assert (score, immediate) == (expected, now)
        kept, value, hits = solve_cell(mass, future, ways, feedback, old=old)
        assert np.array_equal(kept, old) and (value, hits) == (expected, old_now)
        calls += 2
    assert ties
    return dict(solver_calls=calls, triples=tested, alternate_ties_kept=ties)


def check_edits(n, graph, words, base):
    from .exchange import apply, edits

    merges, splits = edits(n, graph)
    for edit in [*merges, *splits]:
        steps = check_scores(n, apply(graph, edit), words)
        assert sum(steps) - sum(base) == edit.delta
        assert steps[edit.t] - base[edit.t] == edit.immediate

    pairs = interactions = 0
    for merge, split in product(merges, splits):
        if abs(merge.t - split.t) < 2:
            continue
        joint = apply(apply(graph, merge), split)
        assert sum(map(len, joint)) == sum(map(len, graph))
        delta = sum(check_scores(n, joint, words)) - sum(base)
        interactions += int(delta != merge.delta + split.delta)
        pairs += 1
    assert pairs
    return dict(merges=len(merges), splits=len(splits), pairs=pairs,
                nonadditive_pairs=interactions)


def audit(n, bits):
    words = decks(n)
    widths = schedules(n, bits)["mass"]
    graph, scores = improve(n, initialize(n, widths))
    steps = check_scores(n, graph, words)
    assert scores[-1] == sum(steps) <= ceiling(n, widths)
    return dict(n=n, bits=bits, values=len(words), widths=widths,
                correct=sum(steps), perfect=totals(n, graph)["perfect"],
                tables=check_tables(graph, bits, words),
                modulo_correct_w_1_to_n_plus_1=check_modulo(n, words),
                backups=check_backups(n), exchange=check_edits(n, graph, words, steps))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the validation assertions")
    rows = [audit(n, bits) for n, bits in ((3, 3), (4, 4), (5, 4))]
    out = Path(__file__).with_name("results") / "tiny.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
