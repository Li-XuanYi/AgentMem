"""E1 diagnostics. Report exact top-k tables, never substitute for task scores."""
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random

from . import depth, mask

ROOT = Path(".aris/delivery38")
B, K = 2, 5


def indices(m):
    while m:
        i = m & -m
        yield i.bit_length() - 1
        m -= i


def describe(truth, core=0):
    """Classify on the whole cube or on its face with the core fixed."""
    minima, monotone = [], True
    for s, yes in enumerate(truth):
        if s & core != core or not yes:
            continue
        if not any(t & s == t for t in minima):
            minima.append(s)
        if any(not truth[s | 1 << i] for i in indices((len(truth)-1) ^ s)):
            monotone = False
    name = ("nonmonotone" if not monotone else "many" if len(minima) > 2 else
            "never" if not minima else "always" if minima == [core] else
            "one" if len(minima) == 1 else "two")
    return name, [s.bit_count() - core.bit_count() for s in minima]


class Meter:
    def __init__(self, n, truth, shuffled=False):
        self.n, self.truth = n, truth
        self.calls = self.reads = self.hidden = 0
        # Fixed cyclic shift independent of the labels. Masking outside a
        # prefix is a no-op. Charge for the full prefix even with a mask.
        self.shift = int(shuffled)

    def query(self, s, cost):
        self.calls += 1
        self.reads += cost
        return self.truth(s)

    def __call__(self, moved, cut, hide=None):
        c = K-B
        assert len(moved) <= B and len(set(moved)) == len(moved)
        assert all(c <= i < self.n for i in moved) and c <= cut <= self.n
        order = list(moved) + [i for i in range(self.n) if i not in moved]
        s = mask.bits(order[:cut])
        if hide is not None:
            assert c <= hide < self.n
            self.hidden += 1
            x = c + (hide - c + self.shift) % (self.n - c)
            s &= ~(1 << x)
        return self.query(s, cut)


def deletion(n, meter):
    """Stronger permission: minimize by sequential deletion, then block one member."""
    full = (1 << n) - 1
    c = K-B

    def shrink(s):
        for i in range(n-1, c-1, -1):
            if s >> i & 1:
                t = s ^ (1 << i)
                if meter.query(t, t.bit_count()):
                    s = t
        return s & ~((1 << c) - 1)

    if not meter.query(full, n):
        return ()
    first = shrink(full)
    for i in indices(first):
        other = full ^ (1 << i)
        if meter.query(other, n-1):
            return first, shrink(other)
    return (first,)


def run_case(n, truth, seed, noise=0.0):
    """truth is a callable. Only the test harness can read the ground truth."""
    if n <= K:
        # The entire window is the sole deployed set. Just ask once.
        return {m: (True, 1, n, 0, 0, 0) for m in METHODS}, 1, False
    c = K-B
    core = (1 << c)-1
    arms = [core | mask.bits(a) for a in combinations(range(c, n), B)]
    gold = {s for s in arms if truth(s)}
    result = {}

    def record(name, meter, pred):
        result[name] = (pred == gold, meter.calls, meter.reads, meter.hidden,
                        len(pred - gold), len(gold - pred))

    assert not noise or n == 50
    for name in METHODS:
        rng = Random(seed)

        def answer(s):
            return bool(truth(s)) ^ bool(noise and rng.random() < noise)

        meter = Meter(n, answer, name == "shift")
        if name == "single":
            mark = depth.recover(n, K, B, n, meter)
            terms = () if mark is None else (mask.bits(mark),)
        elif name == "delete":
            terms = deletion(n, meter)
        elif name == "leave_one":
            terms = ()
            if meter((), n):
                terms = (mask.bits(i for i in range(c, n) if not meter((), n, i)),)
        elif name in ("direct", "by_calls", "by_reads", "both"):
            _, calls, reads, *_ = result["e1"]
            length = {"direct": len(arms), "by_calls": calls, "by_reads": reads//K,
                      "both": min(calls, reads//K)}[name]
            order = arms.copy()
            Random(seed).shuffle(order)
            # Unobserved cells default to failure. Sampling without replacement.
            pred = {s for s in order[:length] if meter(tuple(indices(s ^ core)), K)}
            record(name, meter, pred)
            continue
        else:
            terms = mask.recover(n, K, B, meter, linear=name == "linear",
                                 retry=name != "first")
        if name == "e1":
            assert meter.calls <= 3+B+2*B*(n-c).bit_length()
        pred = {s for s in arms if any(s & w == w for w in terms)}
        record(name, meter, pred)
    return result, len(arms), 0 < len(gold) < len(arms)


METHODS = ("e1", "first", "single", "shift", "linear", "leave_one", "delete",
           "direct", "by_calls", "by_reads", "both")


def update(totals, results, size):
    totals["n"] += 1
    totals["cells"] += size
    e1 = results["e1"][0]
    for key, (ok, calls, reads, hidden, fp, fn) in results.items():
        stats = totals.setdefault(key, Counter())
        stats.update(exact=int(ok), calls=calls, reads=reads, masks=hidden,
                     fp=fp, fn=fn, fixes_by_e1=int(e1 and not ok),
                     losses_by_e1=int(ok and not e1))
        stats["max_calls"] = max(stats["max_calls"], calls)


def public(cases):
    groups = defaultdict(Counter)
    profiles = defaultdict(lambda: defaultdict(Counter))
    for i, (split, table) in enumerate(cases):
        n = (len(table)-1).bit_length()
        assert 1 << n == len(table)
        results, size, variable = run_case(n, table.__getitem__, 17+i)
        family = "babi" if split in ("qa2", "qa3") else "catch"
        for key in (split, family, "all"):
            update(groups[key], results, size)
        model, sizes = describe(table)
        p = profiles[split]
        p["global"][model] += 1
        p["minima"][len(sizes)] += 1
        p["sizes"].update(sizes)
        if n <= K:
            continue
        face, lengths = describe(table, (1 << (K-B))-1)
        p["face"][face] += 1
        p["face_sizes"].update(lengths)
        for key in (split, family, "all"):
            update(groups[key+"/long"], results, size)
            if variable:
                update(groups[key+"/variable"], results, size)
        update(groups["face/"+face], results, size)
        if face not in ("many", "nonmonotone"):
            assert results["e1"][0] and results["linear"][0] and results["delete"][0]
    assert [groups[k]["n"] for k in ("qa2", "qa3", "source_native", "fresh")] == [100, 100, 320, 320]
    return {"profiles": profiles, "groups": groups}


def synthetic():
    n = 50
    c = K-B
    x = 1 << c
    out = defaultdict(Counter)
    families = {
        "star": [(x, mask.bits(a)) for a in combinations(range(c+1, n), B)] + [(x,), ()],
        "overflow": [(mask.bits((3, 4, 5)), mask.bits((6, j))) for j in range(7, n)],
        "third": [(mask.bits((3, 4)), mask.bits((3, 5)), mask.bits((4, j))) for j in range(6, n)],
        "noise_1pct": [(x, mask.bits((4, 49)))] * 500,
    }
    for family, rows in families.items():
        for i, terms in enumerate(rows):
            def success(s):
                return any(s & w == w for w in terms)
            results, size, _ = run_case(n, success, 17+i, .01 if family == "noise_1pct" else 0)
            if family in ("star", "overflow"):
                assert results["e1"][0] and results["linear"][0] and results["delete"][0]
            assert size == comb(47, 2)
            update(out[family], results, size)
    return out


if __name__ == "__main__":
    from .mask_data import cases

    report = public(cases())
    report["synthetic"] = synthetic()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"mask.json").write_text(json.dumps(report, sort_keys=True), encoding="utf8")
    for name in ("babi/long", "source_native/long", "fresh/long", "all/variable", "face/two"):
        g = report["groups"].get(name)
        if g:
            print(name, g["n"], {m: g[m]["exact"] for m in METHODS})
