"""B1/B3 mechanism study. Run at repo root after assets.py."""
import csv
from collections import Counter
import importlib.util
import json
import random

from .assets import ROOT, MODEL, PROMPT, DATA, HERE, main as verify
from .state import HAND, VERBS, PLACES, EVENT, answer, curves, feedback, fit, parse, path, positive

ALL = frozenset(VERBS)
LIFETIMES = [0, 1, 2, 4, 8, 16, 32, None]


def grader():
    filename = ROOT / "upstream/babilong/metrics.py"
    spec = importlib.util.spec_from_file_location("metrics", filename)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)

    def grade(task, row, guess):
        return int(obj.compare_answers(row["target"].strip(), guess, row["question"],
                                       obj.TASK_LABELS[task]))
    return grade


def sig(row):
    return tuple(m[0] for m in EVENT.finditer(row["input"]))


def data(task, length, dataset="babilong"):
    return json.loads((DATA / dataset / task / (length + ".json")).read_bytes())


def split():
    exclude = set()
    tests = {}
    for task in ("qa2", "qa3"):
        for length in ("0k", "4k", "16k"):
            rows = data(task, length)
            exclude.update(map(sig, rows))
            if length == "0k":
                continue
            filename = ROOT / "evals" / MODEL / f"{task}_{length}_{PROMPT}.csv"
            with filename.open(encoding="utf-8", newline="") as f:
                pred = list(csv.DictReader(f))
            if len(rows) != 100 or len(pred) != len(rows):
                raise ValueError("Test size")
            for i, (r, p) in enumerate(zip(rows, pred)):
                if int(p["index"]) != i or p["question"].strip() != r["question"].strip():
                    raise ValueError("Misaligned question")
            tests[task, length] = list(zip(rows, pred))
    for task in ("qa2", "qa3"):
        for (x, _), (y, _) in zip(tests[task, "4k"], tests[task, "16k"]):
            if sig(x) != sig(y) or x["question"].strip() != y["question"].strip():
                raise ValueError("Cannot reuse paired length keys")
    if len({sig(x) for q in ("qa2", "qa3") for x, _ in tests[q, "16k"]}) != 200:
        raise ValueError("Cluster by distinct stories")
    train = [r for r in data("qa2", "0k", "babilong-train-5k-samples") if sig(r) not in exclude]
    return train, tests


def train_models(train, grade):
    b1, b3 = [], []
    lifetime, broad = Counter(), Counter()
    calls = 0
    for r in train:
        es, q = list(parse(r["input"])), r["question"]
        def judge(loc):
            return grade("qa2", r, PLACES[loc-1])
        sample = feedback(es, q, judge)
        if sample:
            b1.append(sample)
        sample = curves(es, q, judge)
        if sample:
            b3.append(sample)
        for ttl in LIFETIMES:
            lifetime[ttl] += grade("qa2", r, answer(es, q, ALL, ttl))
        info = path(es, q)
        if info:
            verb = info[0]
            broad[verb] += grade("qa2", r, answer(es, q, ALL)) - grade("qa2", r, answer(es, q, ()))
            calls += 2
    paired, direct, n = fit(b1)
    stop, direct_curve = Counter(), Counter()
    for verb, clean, diff, _ in b3:
        stop[verb] += int(clean)
        direct_curve[verb] += diff
    ttl = max(LIFETIMES, key=lifetime.get)
    rules = {"B1": (paired, None), "same_rewards": (direct, None),
             "all_moves": (positive(broad), None), "B3": (ALL - positive(stop), None),
             "curve_direct": (ALL - positive({v: -k for v, k in direct_curve.items()}), None),
             "semantics": (HAND, None), "never": (frozenset(), None),
             "always": (ALL, None), "lifetime": (ALL, ttl)}
    for seed in (17, 43, 91):
        rules[f"shuffle_{seed}"] = (fit(b1, seed)[0], None)
    meta = dict(n_train=len(train), excluded=5000-len(train),
                b1_eligible=len(b1), b1_matched=n, b1_calls=2*len(b1), broad_calls=calls,
                b3_curves=len(b3), clean_stops=stop, b3_calls=sum(c[-1] for c in b3),
                lifetime_calls=len(train)*len(LIFETIMES), ttl=ttl,
                rules={k: sorted(v[0]) for k, v in rules.items()})
    return rules, b1, meta


def contrast(a, b):
    import numpy as np
    from scipy.stats import binomtest

    delta = np.subtract(a, b)
    up, down = int((delta > 0).sum()), int((delta < 0).sum())
    p = binomtest(up, up + down).pvalue if up + down else 1.
    draws = np.random.default_rng(17).choice(delta, size=(20000, len(a))).mean(axis=1)
    return dict(n=len(a), wins=up, losses=down, diff_pp=float(100*delta.mean()),
                ci_pp=np.round(np.percentile(draws*100, [2.5, 97.5]), 3).tolist(), p=float(p))


def probe(samples, active):
    by_key = Counter((k, d) for v, k, d in samples if d)
    eligible = [(v, d) for v, k, d in samples if d and by_key[k, -d]]
    pairs = [(v, w) for v, k, d in samples if d == 1
             for w, l, f in samples if f == -1 and l == k]
    return dict(eligible=len(samples), matched=len(eligible),
                sign_correct=sum((v in active) == (d > 0) for v, d in eligible),
                pairs=len(pairs), both=sum(v in active and w not in active for v, w in pairs))


def run():
    verify()
    grade = grader()
    train, tests = split()
    rules, b1, meta = train_models(train, grade)
    stats = {"train": meta, "length": {}, "prefix": [], "probe": {}}
    bits = {}
    holdout, samples = [], []
    for length in ("16k", "4k"):
        lengths = {}
        joint = {}
        gaps = {"<4096": [], ">=4096": []}
        for task in ("qa2", "qa3"):
            columns = {k: [] for k in ["published", *rules]}
            for i, (r, pred) in enumerate(tests[task, length]):
                q, es = r["question"], list(parse(r["input"]))
                columns["published"].append(grade(task, r, pred["output"]))
                for k, (active, ttl) in rules.items():
                    columns[k].append(grade(task, r, answer(parse(r["input"]), q, active, ttl)))
                if length == "16k":
                    holdout.append((task, es, q, r))
                    if task == "qa2":
                        s = feedback(es, q, lambda x: grade(task, r, PLACES[x - 1]))
                        if s:
                            samples.append(s)
                if task == "qa2" and (info := path(es, q)):
                    gaps["<4096" if info[-1] < 4096 else ">=4096"].append(i)
            lengths[task] = {k: sum(v) for k, v in columns.items()}
            for name, values in columns.items():
                joint.setdefault(name, []).extend(values)
        lengths["gap_chars_qa2"] = {g: dict(n=len(ids), **{
            k: sum(joint[k][i] for i in ids) for k in ("B3", "lifetime", "semantics")})
            for g, ids in gaps.items()}
        lengths["correct"] = {k: sum(v) for k, v in joint.items()}
        lengths["paired"] = {k + "-" + base: contrast(joint[k], joint[base])
                             for k, rival in [("B1", "same_rewards"), ("B3", "curve_direct")]
                             for base in ["published", "semantics", rival, "lifetime"]}
        stats["length"][length] = lengths
        bits[length] = {k: "".join(map(str, v)) for k, v in joint.items()}
    for name in ("B1", "same_rewards", "always", "shuffle_17", "semantics"):
        stats["probe"][name] = probe(samples, rules[name][0])
    for seed in (17, 43, 91):
        group = b1.copy()
        random.Random(seed).shuffle(group)
        for size in [16, 64, 256, 1024, len(group)]:
            size = min(size, len(group))
            learned, raw, n = fit(group[:size])
            def acc(rule):
                return sum(grade(t, r, answer(es, q, rule)) for t, es, q, r in holdout)
            stats["prefix"].append(dict(seed=seed, n=size, calls=2*size, matched=n,
                                        paired=acc(learned), direct=acc(raw)))
    stats["bits_qa2_then_qa3"] = bits
    return stats


if __name__ == "__main__":
    result = run()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps(result["train"]))
    print(json.dumps(result["length"]["16k"]))
    print(result["probe"])
