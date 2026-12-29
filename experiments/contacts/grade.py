"""Grade immutable predictions and recompute the older hand-specified language control."""
from collections import defaultdict
from math import comb
import runpy
from statistics import mean

from experiments.decision_memory.story import state as hand
from .assets import (HERE, ROOT, REPORTS, COHORTS, cohort, digest, previous, put,
                     read, verify)


def compare(x, y):
    if len(x) != len(y) or not x:
        raise ValueError("invalid comparison")
    a = sum(i and not j for i, j in zip(x, y))
    b = sum(j and not i for i, j in zip(x, y))
    p = min(1., (2*sum(comb(a+b, k) for k in range(min(a, b)+1)))/(1 << (a+b)))
    return dict(repaired=a, harmed=b, n=len(x), delta=(a-b)/len(x), p=p)


def hand_control(text, task, question):
    events = list(hand.parse(text))
    if task in (2, 3):
        return hand.answer(events, question, hand.HAND), len(events)
    x = next((name for name in hand.PEOPLE if name in question), None)
    owners = {}
    for event in events:
        if event.item != -1:
            owners[hand.THINGS[event.item]] = (hand.PEOPLE[event.person]
                                               if event.verb in hand.HAND else None)
    things = [item for item, owner in owners.items() if owner == x]
    value = (("none", "one", "two", "three")[len(things)] if task == 7 else
             (",".join(things) or "nothing"))
    return value, len(events)


def aggregate(examples):
    common = set.intersection(*(set(r) for r in examples))
    values = {m: [r[m] for r in examples] for m in sorted(common)}
    exact = {m: sum(v) for m, v in values.items()}
    comparisons = {m: compare(values["contact"], v) for m, v in values.items()
                   if "_" not in m and m != "contact"}
    curves = defaultdict(list)
    for k, v in exact.items():
        if "_" in k:
            family, variant, index = k.split("_")
            if family == "random":
                continue
            curves[f"{family}_{variant}"].append((int(index), v))
    random = [mean(exact[f"random_{s}_{k}"] for s in range(10)) for k in range(1, 13)]
    return dict(n=len(examples), correct={k: v for k, v in exact.items() if "_" not in k},
                comparisons=comparisons, random=random,
                curves={k: [n for _, n in sorted(v)] for k, v in curves.items()})


def main():
    verify()
    manifest = read(ROOT/"freeze.json")
    for name, expected in manifest.items():
        if digest(ROOT/name) != expected:
            raise ValueError("modified prediction")
    if manifest != read(HERE/"results/freeze.json"):
        raise ValueError("different frozen predictions")
    # Pinned, hash-checked upstream author metric.
    judge = runpy.run_path(str(previous.ROOT/"upstream/babilong/metrics.py"))
    score = judge["compare_answers"]
    labels = judge["TASK_LABELS"]
    report, data, fresh, outcomes = {}, {}, {}, {}
    cover = {}
    for key in COHORTS:
        t = int(key[-1])
        targets = cohort(key, True)
        inputs = cohort(key)
        archive = read(ROOT/f"{key}.json")
        hand_pred = [hand_control(r["input"], t, r["question"]) for r in inputs]
        pred = archive["predictions"]
        pred["hand"] = [a for a, _ in hand_pred]
        if any(len(r) != len(inputs) for r in pred.values()):
            raise ValueError("short predictions")
        rows, misses = [], []
        for i, (row, target) in enumerate(zip(inputs, targets, strict=True)):
            answers = {val[i] for val in pred.values()}
            scored = {a: bool(score(target["target"], a, row["question"], labels[f"qa{t}"]))
                      for a in answers}
            got = {m: scored[v[i]] for m, v in pred.items()}
            if not got["contact"]:
                misses.append(i)
            rows.append(got)
        cover[key] = dict(hand_events=sum(n for _, n in hand_pred), errors=misses,
                          disagreement={m: sum(x != y for x, y in zip(
                              pred["contact"], p)) for m, p in pred.items() if "_" not in m})
        data[key] = rows
        fresh[key] = [r for r, f in zip(rows, archive["masks"]["fresh"]) if f]
        report[key] = aggregate(rows)
        outcomes[key] = {k: "".join("1" if r[k] else "0" for r in rows)
                         for k in pred if "_" not in k}
        print(key, report[key]["correct"], flush=True)
    for name, group, keys in [
        ("primary", data, ("main2", "main3", "main7", "main8")),
        ("original_pair", data, ("main2", "main3")),
        ("inverse_short", data, ("short7", "short8")),
        ("large", data, ("large2", "large3")),
        ("fresh", fresh, ("large2", "large3")),
        ("fresh2", fresh, ("large2",)),
        ("fresh3", fresh, ("large3",)),
    ]:
        report[name] = aggregate([r for k in keys for r in group[k]])
        print(name, report[name]["correct"], flush=True)
    put(REPORTS/"grade.json", report)
    put(REPORTS/"diagnosis.json", cover)
    put(REPORTS/"hits.json", outcomes)
    put(REPORTS/"fit.json", read(ROOT/"fit.json"))


if __name__ == "__main__":
    main()
