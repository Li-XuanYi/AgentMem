"""Aggregate training seeds, not transitions, checkpoints or targets."""
from collections import Counter
import json
from pathlib import Path
import statistics

from .policy import METHODS

HERE = Path(__file__).resolve().parent


def exact(deltas):
    """Dynamic programming on integer multiples of 1 / (2 targets x 250 x 5)."""
    dist = {0: 1}
    for d in deltas:
        nxt = Counter()
        for mass, n in dist.items():
            nxt[mass - d] += n
            nxt[mass + d] += n
        dist = nxt
    return sum(n for s, n in dist.items() if abs(s) >= abs(sum(deltas))) / sum(dist.values())


def paired(rows, k):
    import numpy as np

    d = np.array([r["r2"]["primary"] - r[k]["primary"] for r in rows])
    scaled = np.rint(d * 2500)
    if np.max(np.abs(d * 2500 - scaled)) > 1e-6:
        raise ValueError("Unexpected return grid")
    draws = np.random.default_rng(36).choice(d, size=(20_000, len(rows))).mean(1)
    return {"diff": round(float(d.mean()), 6), "p": exact(list(map(int, scaled))),
            "ci": np.quantile(draws, [.025, .975]).round(6).tolist(),
            "wins": int(sum(scaled > 0)), "losses": int(sum(scaled < 0)),
            "same_path_sequence": sum(r[k]["option_sequence"] == r["r2"]["option_sequence"]
                                      for r in rows)}


def report(rows, methods=METHODS):
    out = {}
    for k in methods:
        cases = [r[k] for r in rows]
        def avg(f):
            return round(statistics.mean(f(c) for c in cases), 6)
        summary = dict(primary=avg(lambda c: c["primary"]),
                       curve=[avg(lambda c: c["checkpoints"][str(n)]["value"])
                              for n in (16, 32, 64, 128, 256)],
                       terminal=avg(lambda c: c["checkpoints"]["256"]["terminal"]),
                       perfect=sum(c["checkpoints"]["256"]["value"] == 1 for c in cases),
                       distinct=avg(lambda c: int(c["checkpoints"]["256"]["different"])),
                       return_total=avg(lambda c: c["train_return"]),
                       train_steps=sum(c["steps"] for c in cases),
                       eval_steps=sum(x["eval_steps"] for c in cases for x in
                                      [*c["checkpoints"].values(), *c.get("transfer", {}).values()]),
                       table_bytes_max=max(c["table_bytes"] for c in cases),
                       policy_bytes_max=max(v["policy_bytes"] for c in cases
                                            for v in c["checkpoints"].values()),
                       seconds_avg=avg(lambda c: c["elapsed"]))
        if "transfer" in cases[0]:
            summary.update(lookups=avg(lambda c: c["lookups"]),
                           final_lookup=avg(lambda c: int(c["final_lookup"])),
                           transfer=[avg(lambda c: c["transfer"][str(n)]["value"])
                                     for n in (50, 500)])
        out[k] = summary
    return {"n": len(rows), "means": out,
            "paired": {k: paired(rows, k) for k in methods if k != "r2"},
            "by_seed": {k: [[round(row[k]["primary"], 6),
                             round(row[k]["checkpoints"]["256"]["value"], 6)]
                            for row in rows] for k in methods}}


def analyze(path):
    raw = json.loads(path.read_bytes())
    result = {}
    for name, active, permuted in (("primary", True, True), ("passive", False, True),
                                   ("identity", True, False)):
        group = [r for r in raw if r["active"] == active and r["permuted"] == permuted]
        if [r["seed"] for r in group] != list(range(100, 132 if permuted else 110)):
            raise ValueError("Seed coverage failure")
        result[name] = report([r["methods"] for r in group])
    return result


if __name__ == "__main__":
    result = analyze(Path(".aris/r36/records.json"))
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result["primary"]["paired"]))
