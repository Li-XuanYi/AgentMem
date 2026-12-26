"""Terminal-only paired ablations of a pooled nearest-centroid service.

Run from the workspace with python -X utf8 experiments/archive/invention/transport-paired.py.
The controller sees anonymous transition tables and counts of one-bit replies.
The auditor alone replays all early interventions to obtain ground truth.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import platform
import runpy

import numpy as np
import sklearn
from sklearn.datasets import load_digits


cycle = runpy.run_path(str(Path(__file__).with_name("transport-cycle.py")))
model = cycle["model"]
SLOTS = np.arange(6)
PAIRS = list(combinations(range(6), 2))
EVENTS = np.array([[1, 0, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
READ = np.argsort(EVENTS, axis=1)
DEPTH, INITIAL, EXTRA, BLOCK = 32, 40, 20, 10
BITS = 1 << np.arange(15)
UNIVERSE = np.arange(1 << 15)


def split_digits():
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)
    rng = np.random.default_rng(73457)
    by_label = [rng.permutation(np.flatnonzero(y == i)) for i in range(10)]
    cal = np.stack([s[:6] for s in by_label], axis=1)
    train = np.stack([s[6:102] for s in by_label]).reshape(10, 6, 16).transpose(1, 0, 2)
    test = rng.permutation(np.concatenate([s[102:] for s in by_label]))
    all_ids = np.r_[cal.ravel(), train.ravel(), test]
    assert np.array_equal(np.sort(all_ids), np.arange(len(X)))
    return X, y, cal, train, test


def replay(rows, word, disabled=None):
    """Reference implementation: a flag travels with each complete row."""
    flags = np.zeros(6, bool)
    if disabled is not None:
        flags[list(disabled)] = True
    for a in word:
        rows, flags = rows[READ[a]], flags[READ[a]]
    return rows, flags


def calibrate(rows):
    tags = dict(zip(PAIRS, np.random.default_rng(957).permutation(15).tolist()))
    by_tag = {v: k for k, v in tags.items()}

    def endpoint(word):
        _, flags = replay(rows, word, (0, 1))
        return tags[tuple(np.flatnonzero(flags))]

    words, T, calls = model["env"]["language"](endpoint, range(2))
    # The service resolves labels. The compiler only receives T.
    physical = [by_tag[endpoint(w)] for w in words]
    assert len(set(physical)) == len(PAIRS)
    return T, physical, dict(words=words, transitions=T, calls=calls,
                             label_lookups=len(words), physical_pairs=physical)


def compile_probes(T):
    G, tables = model["machines"](T, 6)
    cats = [model["catalog"](G, q, 15) for q in tables]
    menu = cycle["compile_menu"](tables, cats, 15)
    old = max(range(len(cats)), key=lambda j: len(set(cats[j]["codes"][0])))
    fixed = cats[old]["codes"]
    signatures = {name: model["together"]([c["codes"][level] for c in cats])
                  for name, level in [("one", 0), ("two", 1), ("all", -1)]}
    signatures.update(fixed_two=fixed[1], fixed_all=fixed[-1])
    assert len(set(fixed[0])) == len(set(signatures["one"]))
    assert len(G) == 720 and len(cats) == 4 and len(menu) == 75
    controllers = [cycle["materialize"](m, G, tables, cats) for m in menu]
    # Verify every start and every reachable terminal state, on both buttons.
    # Thus every path pushes forward the uniform stencil exactly.
    for m, (A, start, bank) in zip(menu, controllers):
        probes = np.array([sum(1 << i for i in o) for o in bank[start]])
        exact = ((UNIVERSE[:, None] & probes) == probes).mean(axis=1)
        assert np.array_equal(exact, m["p"])
        for z, options in enumerate(bank):
            for a, trans in enumerate(T):
                pushed = {tuple(sorted(trans[i] for i in o)) for o in options}
                target = {tuple(sorted(o)) for o in bank[A[a][z]]}
                assert pushed == target and len(pushed) == len(options)
    return signatures, menu, controllers, old


def classify(centers, scale, X):
    # All four active shards contain the same number of examples per digit.
    # Integer distances, with the input-only term omitted. Label breaks ties.
    scores = ((centers * centers).sum(-1)[:, None, :]
              - 2 * scale * np.einsum("bcp,kp->bkc", centers, X))
    return scores.argmin(axis=-1)


def make_terminal(centers, shots, physical, controllers):
    """Service and monitor simulator. Each vector lane is an independent run."""
    active = np.array([[i for i in SLOTS if i not in e] for e in physical])
    count = len(controllers)
    trans = np.zeros((count, 2, 6), dtype=int)
    init = np.zeros(count, int)
    bank = np.zeros((count, 6, 60, 2), int)
    sizes = np.zeros(count, int)
    for m, (A, s, choices) in enumerate(controllers):
        init[m] = s
        trans[m, :, :len(A[0])] = A
        sizes[m] = len(choices[0])
        for z, options in enumerate(choices):
            bank[m, z, :len(options), :len(options[0])] = options

    def bind(X, y):
        def query(ids, repeat, arity, rng):
            arms = np.repeat(ids, repeat)
            n = len(arms)
            world = np.broadcast_to(SLOTS, (n, 6))
            lane = np.arange(n)
            z = init[arms]
            for buttons in rng.integers(2, size=(DEPTH, n)):
                z = trans[arms, buttons, z]             # private monitor only
                world = world[lane[:, None], READ[buttons]]  # tool only
            indexes = rng.integers(sizes[arms])
            programs = bank[arms, z, indexes, :arity]   # no world read
            keep = world[lane[:, None, None], active[programs]]
            # Independent copies of the same terminal service. Collapse equal
            # sets of retained rows only after all choices have been committed.
            sets, inv = np.unique(np.sort(keep.reshape(-1, 4)), axis=0, return_inverse=True)
            labels = classify(centers[sets].sum(axis=1), 4 * shots, X)
            correct = (labels == y).all(axis=1)[inv.reshape(n, arity)]
            return correct.all(axis=1).reshape(len(ids), repeat).sum(axis=1)
        return query
    return bind


def audit(centers, shots, physical, T, X, y, seed):
    """Independent early-disable execution using literal squared distances."""
    rng = np.random.default_rng(seed)
    word = rng.integers(2, size=DEPTH)
    late, _ = replay(centers, word)
    results = []
    for i, pair in enumerate(physical):
        early, flags = replay(centers, word, pair)
        j = i
        for a in word:
            j = T[a][j]
        assert np.array_equal(early, late)
        assert tuple(np.flatnonzero(flags)) == physical[j]
        pooled = early[~flags].sum(axis=0)
        labels = ((X[:, None] * (4 * shots) - pooled) ** 2).sum(-1).argmin(-1)
        other = np.delete(late, physical[j], axis=0).sum(axis=0)
        assert np.array_equal(labels, classify(other[None], 4 * shots, X)[0])
        results.append(labels == y)
    return np.stack(results, axis=1)


def counts(values):
    return dict(sorted(Counter(map(int, values)).items()))


def equivalence(S, masks, universe):
    """Number of compatible *distinct* tables per task, ignoring repetitions."""
    return {k: np.bincount(z[universe], minlength=z.max() + 1)[z[masks]]
            for k, z in S.items()}


def subsets(eq):
    one = eq["one"] > 1
    solved = eq["two"] == 1
    return dict(all=np.ones_like(one), one_ambiguous=one,
                fixed_two_suffices=one & (eq["fixed_two"] == 1),
                switching_needed=(eq["fixed_two"] > 1) & solved,
                switching_even_vs_unlimited=(eq["fixed_all"] > 1) & solved,
                still_ambiguous=~solved)


def describe(S, masks):
    observed = np.unique(masks)
    out = dict(tasks=len(masks), distinct=len(observed), weights=counts(
        int(f).bit_count() for f in masks), masks=counts(masks))
    for key, domain in [("unrestricted", UNIVERSE), ("observed_only", observed)]:
        eq = equivalence(S, masks, domain)
        out[key] = dict(sizes={k: counts(z) for k, z in eq.items()},
                        tasks={k: int(v.sum()) for k, v in subsets(eq).items()},
                        distinct={k: len(np.unique(masks[v])) for k, v in subsets(eq).items()})
    return out


def examples(S, masks, menu):
    out = {}
    observed = np.unique(masks)
    for key, domain in [("observed_only", observed), ("unrestricted", UNIVERSE)]:
        eq = equivalence(S, masks, domain)
        for name, selected in subsets(eq).items():
            if name in ("all", "one_ambiguous") or not selected.any():
                continue
            i = np.flatnonzero(selected)[0]
            f = masks[i]
            level = dict(switching_needed="fixed_two", switching_even_vs_unlimited="fixed_all",
                         fixed_two_suffices="one", still_ambiguous="two")[name]
            g = domain[(domain != f) & (S[level][domain] == S[level][f])][0]
            rows = [m for m in menu if m["p"][f] != m["p"][g]]
            witness = None
            if rows:
                m = max(rows, key=lambda m: abs(m["p"][f] - m["p"][g]))
                witness = {k: m[k] for k in ("id", "machine", "s", "r", "size")}
                witness["numerators"] = [round(m["p"][u] * m["size"]) for u in (f, g)]
                assert m["r"] == 2
            js = np.flatnonzero(masks == g)
            out[key + "/" + name] = dict(ids=[int(i), int(js[0]) if len(js) else None],
                                          masks=[int(f), int(g)], witness=witness)
    return out


def make_fit(S, menu, old):
    single = [m["id"] for m in menu if m["machine"] == old and m["r"] == 1]
    paired = [m["id"] for m in menu if m["r"] == 2]
    fixed = [j for j in paired if menu[j]["machine"] == old]
    assert len(single) == 12 and len(fixed) == 30
    probs = np.stack([m["p"] for m in menu])
    # Compress the likelihood calculation by the exact single-probe signature.
    code = S["one"]
    _, first = np.unique(code, return_index=True)
    P = probs[np.ix_(single, first)]
    assert np.array_equal(P[:, code], probs[single])
    with np.errstate(divide="ignore"):
        lp = np.log(P)
        lq = np.log1p(-P)

    def pilot(hits, limit):
        ll = np.zeros(len(first))
        for h, a, b in zip(hits, lp, lq):
            if h:
                ll += h * a
            if h < limit:
                ll += (limit - h) * b
        assert np.isfinite(ll.max())
        return np.flatnonzero((ll >= ll.max() - 1.e-9)[code])

    def update(query, C, pool, seed):
        rng = np.random.default_rng(seed)
        ll = np.zeros(len(C))
        p = probs[np.ix_(pool, C)]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = np.nan_to_num(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
        trace = []
        for _ in range(len(single) * EXTRA // (2 * BLOCK)):
            if len(C) == 1:
                break
            w = np.exp(ll - ll.max())
            w /= w.sum()
            m = np.clip((p * w).sum(axis=1), 0, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                H = np.nan_to_num(-m * np.log2(m) - (1 - m) * np.log2(1 - m))
            gains = H - (ent * w).sum(axis=1)
            if gains.max() < 1.e-12:
                break
            r = np.flatnonzero(gains >= gains.max() - 1.e-12)[0]
            arm = pool[r]
            h = int(query([arm], BLOCK, 2, rng)[0])
            trace.append([arm, h])
            nxt = ll + cycle["loglike"](p[r], h, BLOCK)
            if not np.isfinite(nxt.max()):
                return C, trace, True
            ll = nxt
        return C[ll >= ll.max() - 1.e-9], trace, False

    def fit(query, seed):
        initial = query(single, INITIAL, 1, np.random.default_rng(seed))
        C = pilot(initial, INITIAL)
        extra = query(single, EXTRA, 1, np.random.default_rng(seed + 1))
        one = pilot(initial + extra, INITIAL + EXTRA)
        old_fit, old_log, old_cancel = update(query, C, fixed, seed + 2)
        new_fit, new_log, new_cancel = update(query, C, paired, seed + 2)
        return dict(hits=initial.tolist(), extra=extra.tolist(),
                    ties=dict(pilot=C.tolist(), one=one.tolist(),
                              fixed=old_fit.tolist(), mixed=new_fit.tolist()),
                    trace=dict(fixed=old_log, mixed=new_log),
                    cancelled=dict(fixed=old_cancel, mixed=new_cancel))
    return fit


def summarize(S, menu, old, masks, logs):
    result = {}
    groups = subsets(equivalence(S, masks, UNIVERSE))
    seen = subsets(equivalence(S, masks, np.unique(masks)))
    groups["observed_ambiguous"] = seen["one_ambiguous"]
    groups["observed_switching"] = seen["switching_needed"]
    for name, index in groups.items():
        if not index.any():
            continue
        selected = np.flatnonzero(index)
        group = result[name] = dict(tasks=len(selected))
        for mode in ("pilot", "one", "fixed", "mixed"):
            exact, success, calls, contains, unique = [], [], [], [], []
            switches = cancelled = 0
            probes = Counter()
            for i in selected:
                f, run = int(masks[i]), logs[i]
                C = run["ties"][mode]
                contains.append(int(f in C))
                unique.append(int(f in C and len(C) == 1))
                exact.append(int(f in C) / len(C))
                votes = ((np.array(C)[:, None] & BITS) > 0).sum(axis=0)
                success.append(((f & BITS[votes == votes.max()]) > 0).mean())
                trace = run["trace"].get(mode, [])
                calls.append(12 * (INITIAL + EXTRA * (mode == "one")) + len(trace) * 2 * BLOCK)
                switches += int(any(menu[m]["machine"] != old for m, h in trace))
                cancelled += int(run["cancelled"].get(mode, False))
                probes.update(menu[m]["machine"] for m, h in trace)
            group[mode] = dict(contains=sum(contains), unique_correct=sum(unique),
                               expected_exact=float(np.mean(exact)), choice_hit=float(np.mean(success)),
                               mean_calls=float(np.mean(calls)), total_calls=sum(calls),
                               used_other_machine=switches, cancelled=cancelled,
                               pair_blocks=dict(probes))
            if name == "all":
                group[mode]["by_fold"] = np.reshape(exact, (16, -1)).mean(axis=1).tolist()
    return result


def main():
    X, y, cal, train, test = split_digits()
    T, physical, calibration = calibrate(X[cal])
    S, menu, controllers, old = compile_probes(T)
    fit = make_fit(S, menu, old)
    out = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
               calibration=calibration, train=train.tolist(), cal=cal.tolist(), test=test.tolist(),
               old=old, events=EVENTS.tolist(), depth=DEPTH, initial=INITIAL, extra=EXTRA,
               block=BLOCK, arms=[{k: v for k, v in m.items() if k != "p"} for m in menu],
               universe={k: model["counts"](z) for k, z in S.items()},
               distributions={}, examples={}, logs=[])
    batches = len(test) // 4
    inputs = test[:batches * 4].reshape(batches, 4)
    for shots in (1, 4, 16):
        runs = []
        for fold in range(16 // shots):
            support = train[:, :, fold * shots:(fold + 1) * shots]
            centers = X[support].sum(axis=2)
            if shots == 1:
                bind = make_terminal(centers, shots, physical, controllers)
                for i, ids in enumerate(inputs):
                    seed = 20260600 + 4 * (fold * batches + i)
                    out["logs"].append(fit(bind(X[ids], y[ids]), seed))
            runs.append(audit(centers, shots, physical, T, X[test], y[test], 7940 + fold))
            print("completed", shots, fold, flush=True)
        for size in (1, 4):
            key = f"{shots}x{size}"
            results = np.array(runs)[:, :len(test) // size * size].reshape(-1, size, 15)
            f = results.all(axis=1) @ BITS
            out["distributions"][key] = describe(S, f)
            out["distributions"][key]["tables"] = f.tolist()
            out["examples"][key] = examples(S, f, menu)
            if key == "1x4":
                assert len(f) == len(out["logs"])
                out["finite"] = summarize(S, menu, old, f, out["logs"])
    out["examples"]["synthetic"] = examples(S, UNIVERSE, menu)["unrestricted/still_ambiguous"]
    return out


if __name__ == "__main__":
    report = main()
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    print(report["universe"], report["finite"]["all"])
