"""Paired effects and identification diagnostics. No test feedback to fit.py."""
import csv
import json
from statistics import mean

import numpy as np

from experiments.errands.score import inference, paired
from .data import OUT, write
from .evaluate import load
from .fit import HAND, values
from .rules import N


def group(rows):
    tasks = [{"arms": {"expert": r["expert"], "learned": r["learned"]}} for r in rows]
    metrics = paired(tasks, "expert", "learned")
    del metrics["differ_from_ledger"]
    return metrics


def effects(rows):
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                steps=sum(r["steps"] for r in rows), reward=mean(r["reward"] for r in rows),
                timeouts=sum(r["truncated"] for r in rows))


def family(rows):
    # The location of the intervention is fixed and upstream actions are identical.
    total = np.zeros(N)
    saved, fails, wrong, fp, fn = (np.zeros(N, dtype=np.int64) for _ in range(5))
    for row in rows:
        if not row.get("called"):
            continue
        e, o = row["expert"], row["omit"]
        decision = values(row["prefix"]).astype(np.int64)
        assert bool(decision[HAND]) == bool(row["hits"])
        total += decision * (o["reward"] - e["reward"])
        saved += decision * (e["steps"] - o["steps"])
        fails += decision * (e["success"] - o["success"])
        fp += decision * int(not row["hits"])
        fn += (1-decision) * int(bool(row["hits"]))
    wrong[:] = fp + fn
    return dict(avg_delta=total/len(rows), steps_saved=saved, extra_failures=fails,
                prefix_errors=wrong, false_skip=fp, missed=fn)


def detail(stats, model):
    ids = model["ids"]
    out = {}
    for k, v in stats.items():
        x = v[ids]
        out[k] = dict(chosen=x[0].item(), low=x.min().item(), high=x.max().item())
    out["distinct_handover_errors"] = len(set(map(int, stats["prefix_errors"][ids])))
    out["exact_handover"] = int((stats["prefix_errors"][ids] == 0).sum())
    return out


def breakdown(rows):
    parts = {}
    for r in rows:
        if "cut" not in r:
            continue
        t, h = r["cut"], r["hits"]
        labels = ["eligible", "then" + str(r["widths"][1])]
        if not r["called"]:
            labels.append("no_decision")
        else:
            labels.append("called")
            if h:
                labels.append("recorded")
                if h[-1] == t:
                    labels.append("at_handover")
                else:
                    labels.append("strictly_before")
                    for x in (16, 32):
                        if t - h[-1] >= x:
                            labels.append("age" + str(x))
                    labels.append("repeated" if len(h) > 1 else "once")
            else:
                labels.append("absent")
                if r["later"]:
                    labels.append("later_only")
                    if r["omit"]["success"]:
                        labels.append("late_success")
        for key in labels:
            parts.setdefault(key, []).append(r)
    return {k: group(v) for k, v in parts.items()}


def curves(data, stats):
    out = {}
    for mode, curve in data.items():
        out[mode] = {}
        for n, fitted in curve.items():
            ids = [r["program"] for r in fitted]
            out[mode][n] = dict(
                groups=len(ids), mean_steps=mean(r["steps"] for r in fitted),
                unique_reference=sum(r["solutions"] == 1 and r["program"] == HAND for r in fitted),
                contains_reference=sum(r["hand_optimal"] for r in fitted),
                mean_metrics={k: float(v[ids].mean()) for k, v in stats.items()})
    return out


def summarize(rows, fit):
    models = fit["models"]
    stats = family(rows)
    ms = {name: detail(stats, model) for name, model in models.items()}
    main = group(rows)
    main.update(inference([{"arms": {"expert": r["expert"], "ledger": r["learned"]}}
                           for r in rows]))
    assert abs(ms["whole"]["avg_delta"]["chosen"] - main["avg_delta"]) < 1e-12
    assert ms["whole"]["steps_saved"]["chosen"] == main["steps_saved"]
    assert ms["whole"]["extra_failures"]["chosen"] == main["harms"] - main["repairs"]
    eligible = [r for r in rows if "cut" in r]
    checks = dict(eligible=len(eligible), distinct_layouts=len({r["layout"] for r in rows}),
                  same_as_hand=sum(r["hand_identical"] for r in eligible))
    actions = {m: effects([r.get(m, r["expert"]) for r in rows])
               for m in ("expert", "learned", "hand", "omit")}
    age = [r["cut"] - r["hits"][-1] for r in eligible if r["called"] and r["hits"]
           and r["learned"]["reward"] != r["expert"]["reward"]]
    checks["max_elapsed_changed"] = max(age, default=None)
    checks["omitted"] = {k: effects([r[k] for r in eligible]) for k in ("hand", "omit")}
    return dict(comparison=main, arms=actions, checks=checks, stratified=breakdown(rows),
                models=ms, curve=curves(fit["curve"], stats))


def trace(rows):
    with (OUT / "paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "widths", "expert_steps", "expert_reward", "learned_steps",
                         "learned_reward", "cut", "called", "hits", "skip", "suffix_hits",
                         "omit_steps", "omit_reward", "same_hand"])
        for r in rows:
            cells = [r["seed"], "+".join(map(str, r["widths"]))]
            for k in ("expert", "learned"):
                cells.extend((r[k]["steps"], r[k]["reward"]))
            if "cut" in r:
                cells.extend((r["cut"], int(r["called"]), " ".join(map(str, r["hits"])),
                              int(r["skip"]), r["later"], r["omit"]["steps"],
                              r["omit"]["reward"], int(r["hand_identical"])))
            writer.writerow(cells + [""]*(14-len(cells)))


def main():
    fit = json.loads((OUT / "fit.json").read_bytes())
    rows = load(fit["models"]["whole"]["program"])
    out = summarize(rows, fit)
    trace(rows)
    write(OUT / "summary.json", out)
    print(out["comparison"], out["checks"], out["arms"])
    for k, x in out["stratified"].items():
        print(k, x["n"], x["better"], x["worse"], x["steps_saved"])


if __name__ == "__main__":
    main()
