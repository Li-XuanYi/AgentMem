"""Only public event predictions and observed terminal outcomes enter selection."""
import json
import sys

import numpy as np

from .data import OUT, WORK, write
from .rules import ALL, N, TABLE, describe, members

OR = 14
# Reference only. Neither the optimizer nor its tie break uses this index.
HAND = ((3*7 + 5)*4 + 3)*16 + OR


def values(x):
    return np.unpackbits(np.frombuffer(x.to_bytes(N//8, "little"), dtype=np.uint8),
                         bitorder="little")


def errors(r, mode):
    if mode == "passive":
        return r["expert_end"] ^ (ALL if r["expert"]["success"] else 0)
    state = r["prefix"] if mode == "prefix" else r["end"]
    mismatch = state ^ (ALL if r["probe"]["success"] else 0)
    if mode == "single":
        mismatch |= r["before"]
    return mismatch


def cost(r, mode):
    return ((r["probe"]["steps"] if mode != "passive" else 0)
            + (r["expert"]["steps"] if mode in ("direct", "passive") else 0))


def fit(rows, mode, fixed=False, limit=None):
    spent = count = 0
    loss = np.zeros(N, dtype=np.int64)
    for r in rows:
        steps = cost(r, mode)
        if limit is not None and spent + steps > limit:
            break
        count += 1
        spent += steps
        if mode == "direct":
            # Same native horizon for every (2,1) training mission.
            diff = r["expert"]["reward"] - r["probe"]["reward"]
            assert abs(1000000*diff - round(1000000*diff)) < 1e-6
            loss += values(r["prefix"]).astype(np.int64)*round(1000000*diff)
        else:
            loss += values(errors(r, mode))
    assert count > 0
    if fixed:
        loss[values(TABLE[OR]) == 0] = 2**60
    optimum = int(loss.min())
    ids = np.flatnonzero(loss == optimum).tolist()
    return dict(n=count, steps=spent, trials=count*(1 + int(mode == "direct")),
                loss=optimum, hand_loss=int(loss[HAND]), program=ids[0],
                rule=describe(ids[0]), solutions=len(ids), ids=ids)


def audit(rows):
    success = sum(r["probe"]["success"] for r in rows)
    first = [r for r in rows if r["hits"] and r["hits"][0] <= r["cut"]]
    late = [r for r in rows if r["hits"] and r["hits"][0] > r["cut"]]
    return dict(n=len(rows), last_seed=rows[-1]["seed"], successes=success,
                called=sum(r["called"] for r in rows),
                empty=sum(r["empty"] for r in rows),
                timeout=sum(r["probe"]["truncated"] for r in rows),
                early_or_at=len(first), at=sum(r["hits"][0] == r["cut"] for r in first),
                late=len(late), late_success=sum(r["probe"]["success"] for r in late),
                failed_with_hit=sum(bool(r["hits"]) and not r["probe"]["success"] for r in rows),
                success_without_hit=sum(not r["hits"] and r["probe"]["success"] for r in rows),
                first_late_seeds=[r["seed"] for r in late[:5]])


def main(dev):
    raw = json.loads((WORK / ("dev.json" if dev else "train.json")).read_bytes())
    pools = raw["pools"]
    late = pools["later"]
    limit = sum(cost(r, "full") for r in late)
    controls = {
        "whole": (late, "full", False), "prefix": (late, "prefix", False),
        "whole_OR": (late, "full", True), "passive": (late, "passive", False),
        "pair": (pools["pair"], "full", False),
        "single": (pools["single"], "single", False),
        "single_OR": (pools["single"], "single", True),
        "direct": (late, "direct", False),
        "direct_half": (late[:len(late)//2], "direct", False),
    }
    models, curves = {}, {}
    for name, (rows, mode, fixed) in controls.items():
        models[name] = fit(rows, mode, fixed)
        if models[name]["steps"] > limit:
            models[name + "_cap"] = fit(rows, mode, fixed, limit)
        if name == "direct_half":
            continue
        curves[name] = {}
        for size in (8, 16, 32, 64):
            blocks = [fit(rows[i:i+size], mode, fixed)
                      for i in range(0, len(rows), 64) if i+size <= len(rows)]
            curves[name][size] = [{k: r[k] for k in ("solutions", "program", "steps")}
                                  | {"hand_optimal": HAND in r["ids"]} for r in blocks]
    out = dict(models=models, curve=curves, spent=raw["spent"],
               train={k: audit(pools[k]) for k in ("later", "pair")})
    print(out["train"])
    for name, r in models.items():
        print(name, {k: v for k,v in r.items() if k != "ids"})
    write(WORK / "dev_fit.json" if dev else OUT / "fit.json", out)


if __name__ == "__main__":
    main("--dev" in sys.argv)
