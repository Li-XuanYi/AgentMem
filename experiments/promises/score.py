"""Paired efficacy and fixed-controller accounting. No reselection on test scores."""
import csv
import json
from statistics import mean

from experiments.errands.progress import Program, decode_stages
from experiments.errands.score import paired

from .replicate import collect
from .run import OUT, TEST, WIDTH, WORK, load, save
from .storage import audit


def inference(rows, seed):
    import numpy as np
    diff = np.array([r["arms"]["promise"]["reward"]-r["arms"]["ledger"]["reward"]
                     for r in rows])
    data = diff[diff != 0]
    observed = abs(diff.sum())
    extreme = 0
    rng = np.random.default_rng(seed)
    for _ in range(100):
        signs = rng.integers(0, 2, size=(1000, len(data)), dtype=np.int8)*2-1
        extreme += int((abs(signs @ data) >= observed - 1e-12).sum())
    rng = np.random.default_rng(seed+1)
    boot = np.concatenate([rng.choice(diff, size=(100, len(rows))).mean(axis=1)
                           for _ in range(100)])
    return dict(randomization_p=(extreme+1)/100001, ci=np.quantile(boot, [.025, .975]).tolist())


def attach(rows):
    checks = []
    for start in TEST[::WIDTH]:
        checks.extend(json.loads((WORK / f"checks{start}.json").read_bytes()))
    for r, c in zip(rows, checks, strict=True):
        assert (r["seed"],r["layout"]) == (c["seed"],c["layout"])
        arms = r["arms"]
        assert c["steps"] == arms["ledger"]["steps"]
        if "guard" in c:
            arms["guard"] = dict(**c["guard"], ran=True, vs_plan=int(not c["same"]))
        else:
            assert not c["disagreements"]
            arms["guard"] = dict(arms["promise"], ran=False)
        r["audit"] = c
    return dict(queue_pairs=len(checks), queue_steps=sum(c["steps"] for c in checks),
                invalid_any=sum(bool(c["invalid"]) for c in checks),
                invalid_start=sum(c["initial"] for c in checks),
                invalid_on_ledger_path=sum(c["first"] >= 0 for c in checks),
                guard_diverges_somewhere=sum(bool(c["disagreements"]) for c in checks))


def compare(rows, name="ledger"):
    x = paired(rows, name, "promise")
    del x["differ_from_ledger"]
    x["different_actions"] = sum(bool(r["arms"][name]["vs_plan"]) for r in rows)
    return x


def measure(rows):
    for r in rows:
        task = Program(decode_stages(r["widths"]), tuple(map(tuple, r["targets"])))
        r["cost"] = {mode: audit(task, mode) for mode in ("ledger", "promise")}
    results = {}
    for name in ("ledger", "promise"):
        data = [r["cost"][name] for r in rows]
        totals = {k: sum(v[k] for v in data) for k in data[0]}
        results[name] = dict(total=totals, maximum={k: max(v[k] for v in data) for k in data[0]})
    groups = {}
    for key in ("states", "qbits", "packed"):
        for label, sign in (("less", -1), ("more", 1), ("equal", 0)):
            def category(r):
                a, b = r["cost"]["ledger"][key], r["cost"]["promise"][key]
                return (b > a) - (b < a)
            subset = [r for r in rows if category(r) == sign]
            groups[f"{key}_{label}"] = compare(subset) if subset else {"n": 0}
    results["strata"] = groups
    return results


def save_rows(rows, label):
    names = sorted(rows[0]["arms"])
    with (OUT / f"{label}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = ["seed", "widths", "targets"]
        for k in names:
            columns += [f"{k}_{q}" for q in ("steps", "reward", "differs_from_promise", "ran")]
        for k in ("ledger", "promise"):
            columns += [f"{k}_{q}" for q in ("states", "bits", "bytes")]
        if label == "original":
            columns += ["first_change", "first_invalid_on_ledger"]
        writer.writerow(columns)
        for r in rows:
            cells = [r["seed"], "+".join(map(str,r["widths"])),
                     " ".join((c or "*")+"-"+t for t,c in r["targets"])]
            for k in names:
                p = r["arms"][k]
                cells.extend((p["steps"], p["reward"], int(bool(p["vs_plan"])), int(p["ran"])))
            for k in ("ledger", "promise"):
                p = r["cost"][k]
                cells.extend((p["states"], p["qbits"], p["packed"]))
            if label == "original":
                cells.extend((r["changed"][0]["step"] if r["changed"] else -1, r["audit"]["first"]))
            writer.writerow(cells)


def summarize(rows, label):
    result = {}
    if label == "original":
        result["audit"] = attach(rows)
        result["different_dispatch"] = sum(bool(r["changed"]) for r in rows)
        assert all(not r["arms"]["promise"]["vs_g1"] or r["changed"] for r in rows)
    result["n_layouts"] = len({r["layout"] for r in rows})
    result["arms"] = {}
    result["comparisons"] = {}
    for name in rows[0]["arms"]:
        arm = [r["arms"][name] for r in rows]
        result["arms"][name] = dict(reward=mean(x["reward"] for x in arm),
                                     steps=sum(x["steps"] for x in arm),
                                     successes=sum(x["success"] for x in arm),
                                     timeouts=sum(x["truncated"] for x in arm),
                                     runs=sum(x["ran"] for x in arm))
        if name != "promise":
            result["comparisons"][name] = compare(rows, name)
    result["comparisons"]["ledger"].update(inference(rows, 947 if label=="original" else 1947))
    result["costs"] = measure(rows)
    result["by_shape"] = {}
    for shape in sorted({tuple(r["widths"]) for r in rows}):
        subset = [r for r in rows if tuple(r["widths"]) == shape]
        result["by_shape"]["+".join(map(str,shape))] = compare(subset)
    def difference(r):
        return r["arms"]["ledger"]["steps"] - r["arms"]["promise"]["steps"]
    result["examples"] = [min(rows, key=difference)["seed"], max(rows, key=difference)["seed"]]
    result["raw_cheaper_or_equal"] = sum(
        r["cost"]["promise"]["packed"] >= r["cost"]["promise"]["raw_packed"] for r in rows)
    print(label, result["comparisons"]["ledger"], result["comparisons"]["guard"],
          result["examples"], flush=True)
    save(OUT / f"{label}.json", result, 2)
    save_rows(rows, label)


if __name__ == "__main__":
    import sys
    first = load()
    summarize(first, "original")
    if "--first" not in sys.argv:
        second = collect()
        assert not {r["layout"] for r in first}.intersection(r["layout"] for r in second)
        summarize(second, "replication")
