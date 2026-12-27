"""Find a cross-item dependency without reading or setting controller states."""

from collections import Counter
from itertools import product

from .bound import compile_code, forward, run, threshold


def locate(n, read, locked, target, x):
    """Find neighboring worlds giving different decisions on another item.

    read(S) replays the same continuation, exposing only lock receipts in S.
    Endpoints must disagree on whether the target item is correct.
    """
    lo, hi, probes = 0, len(locked), 0
    while hi-lo > 1:
        mid = (lo+hi)//2
        y = read(set(locked[:mid]))
        probes += 1
        if y[target] == x:
            hi = mid
        else:
            lo = mid
    if hi <= lo or target in locked or not 0 <= target < n:
        raise ValueError("not a cross-item witness")
    return locked[lo], tuple(locked[:lo]), probes


def find(qs, states, play, targets=None):
    """Each play takes an adaptive source and returns locks plus a replay hook.

    Require causal, deterministic, exact play, total replies on shadow worlds,
    and worst-case early cost on the subset below its forward threshold.
    """
    if targets is None:
        targets = set(range(len(qs)))
    required = forward([qs[i] for i in sorted(targets)], states)
    known = []
    for trial in range(1, states+2):
        live = known.copy()
        x = []

        def choose(i, previous_locked):
            if i and i-1 in targets and not previous_locked:
                live[:] = [y for y in live if y[i-1] == x[-1]]
            counts = Counter(y[i] for y in live)
            x.append(min(range(qs[i]), key=lambda v: (counts[v], v)))
            return x[-1]

        locked, read = play(choose)
        if len(set(locked) & targets) >= required:
            raise ValueError("no guaranteed gap")
        cold = read(set())
        j = next((i for i, a in enumerate(x) if i in targets and i not in locked and cold[i] != a), None)
        if j is not None:
            if read(set(locked))[j] != x[j]:
                raise ValueError("baseline not exact")
            donor, context, probes = locate(len(qs), read, locked, j, x[j])
            return dict(trials=trial, bisections=probes, donor=donor, target=j,
                        context=list(context), input=x)
        if cold in known:
            raise AssertionError("old word survived")
        known.append(cold)
    raise AssertionError("state budget or determinism violated")


def oracle(qs, states):
    """Synthetic test fixture. Only play() is passed to find()."""
    menu, _ = compile_code(qs, states)

    def play(choose):
        locked = []
        values = []

        def source():
            for i in range(len(qs)):
                values.append(choose(i, bool(i and i-1 in locked)))
                yield values[-1]

        run(menu, qs, source(), lambda i, x: locked.append(i), lambda i, x: i in locked)

        def read(exposed):
            guesses = {}

            def reply(i, x):
                guesses[i] = x
                return i in exposed

            run(menu, qs, values, lambda i, x: None, reply)
            return tuple(guesses[i] for i in range(len(qs)))
        return locked, read
    return play


def sensitivity(n, states):
    qs = (2,)*n
    play = oracle(qs, states)
    counts = Counter()
    for word in product(range(2), repeat=n):
        flags, read = play(lambda i, prev: word[i])
        orig = read(set(flags))
        if any(orig[i] != x for i, x in enumerate(word) if i not in flags):
            raise AssertionError("invalid original")
        for j in flags:
            shadow = read(set(flags)-{j})
            harm = [i for i, x in enumerate(word) if i not in flags and x != shadow[i]]
            counts["single"] += 1
            if harm:
                counts["other_wrong"] += 1
                counts["local_pass"] += shadow[j] == word[j]
                counts["max_distance"] = max(counts["max_distance"], max(j-i for i in harm))
    return counts


def many(n, states):
    """A certificate for several distinct affected items, using different runs."""
    qs = (2,)*n
    play = oracle(qs, states)
    k = threshold(qs, states)
    pending = set(range(n))
    trials = bisections = 0
    while forward((2,)*len(pending), states) > k:
        w = find(qs, states, play, pending)
        pending.remove(w["target"])
        trials += w["trials"]
        bisections += w["bisections"]
    return dict(targets=n-len(pending), trials=trials, bisections=bisections)


def audit():
    rows = []
    for m in (2, 4, 8):
        for n in (8, 64, 256):
            qs = (2,)*n
            w = find(qs, m, oracle(qs, m))
            flags, read = oracle(qs, m)(lambda i, prev: w["input"][i])
            subset = set(w["context"])
            i, j = w["target"], w["donor"]
            if not (i not in flags and j in flags and read(subset)[i] != w["input"][i]
                    and read(subset | {j})[i] == w["input"][i]):
                raise AssertionError("not a valid witness")
            if n > 8:
                w.pop("input")
                w["context_length"] = len(w.pop("context"))
            rows.append(dict(n=n, states=m, reverse=threshold(qs, m),
                             forward=forward(qs, m), **w,
                             singles=sensitivity(n, m) if n == 8 else None,
                             distinct=many(n, m) if n <= 64 else None))
    return rows
