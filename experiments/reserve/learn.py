"""Logged single-update learning. The only old texts visible at feedback are serialized."""
from collections import Counter
import numpy as np

from experiments.intervals.writer import describe
from experiments.intervals.learn import head, train
from .writer import cut, ranked, run, split, unpack


def successors(data):
    """Return the recovered replacement for every archived winner."""
    visible, spare = split(data)
    w, mode, tiers, counts, _, _ = unpack(data)
    if mode != "slots":
        raise ValueError("expected nested slots")
    order, types, _ = ranked(visible+spare, w, mode, tiers)
    ids = [t.index for t in visible]
    saved = set(ids)
    result = []
    for x in ids:
        new = cut([i for i in order if i != x], types, counts)[0]
        alt = set(new)-saved
        if len(alt) > 1 or not saved-{x} <= set(new):
            raise AssertionError("exchange failed")
        result.append(next(iter(alt), None))
    return ids, result


def examples(data, game, seed):
    visible, spare = split(data)
    w = unpack(data)[0]
    features = {t.index: describe(t)[0] for t in visible+spare}
    features[None] = np.zeros_like(w)
    count = {i: int(game.required[:, i].sum()) if i is not None else 0 for i in features}
    ids, true = successors(data)
    actual = int(game.value(ids).sum())
    # Draw from the identical within-dialogue replacement marginal, including multiplicity.
    rng = np.random.default_rng(seed)
    values = [x for x in true if x is not None]
    rng.shuffle(values)
    random = [values.pop() if x is not None else None for x in true]
    results = {}
    for name, alt in (("learn", true), ("erase", [None]*len(ids)), ("shuffle", random)):
        x = np.array([features[a]-features[b] for a, b in zip(ids, alt)])
        y = np.array([actual-int(game.value([i for i in ids if i != a]+
                                            ([] if b is None else [b])).sum())
                      for a, b in zip(ids, alt)])
        results[name] = x.T@x, x.T@(y-x@w)
        if name == "learn":
            freq = np.array([count[a]-count[b] for a, b in zip(ids, alt)])
            results["freq"] = x.T@x, x.T@(freq-x@w)
            results["zero"] = x.T@x, x.T@y
    return results, Counter(winners=len(ids), replaced=sum(x is not None for x in true),
                            shuffled=sum(x != y for x, y in zip(true, random)))


def teachers(sessions, games, stats, budget, held):
    old = [i for i in range(len(stats)) if i != held]
    if stats[held] is not None or games[held] is not None or sessions[held] is not None:
        raise ValueError("held-out information")
    initial = train(stats, old, ["cite"])["cite"]
    rows, total = [], Counter()
    for i in old:
        w = train(stats, [j for j in old if j != i], ["cite"])["cite"]
        data, _ = run(sessions[i], w, budget)
        sample, info = examples(data, games[i], 5500+i)
        total.update(info)
        rows.append(sample)
    policies = {"base": initial}
    for method in rows[0]:
        gram = sum(s[method][0] for s in rows)
        rhs = sum(s[method][1] for s in rows)
        policies[method] = head(gram, rhs)+(0 if method == "zero" else initial)
    return policies, dict(total)
