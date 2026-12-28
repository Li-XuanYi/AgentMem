"""Label-aware diagnostic upper bounds. Run only after primary scoring."""
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.decision_memory.retrieval.benchmark import split
from . import credit, index
from .data import HASH, ROOT, TARGET, read, save, target_inputs
from .limits import limits
from .run import Cache, top5, verify


def explain():
    if not (ROOT / "summary.json").is_file():
        raise ValueError("score first")
    verify("predict")
    models = read(ROOT / "fit.json")["models"]
    cache = Cache()
    all_rows = read(TARGET, HASH[TARGET])
    _, test, _ = split(all_rows)
    lookup = {row["question_id"]: row for row in all_rows}
    ranks = read(ROOT / "predictions.json")
    distribution = {name: Counter() for name in ("half", "w3")}
    sides = {name: Counter() for name in distribution}
    always = 0
    for row in test:
        docs = target_inputs(lookup[row.qid])
        features, arrays = index.alternatives(docs, [row.query], cache)
        choices = [credit.select(models, x) for x in features]
        values = [a[0].tolist() for a in arrays]
        for name in ("half", *models):
            base = [max(1, (len(x)+1)//2)-1 if name == "half" else c[name]
                    for x, c in zip(features, choices)]
            scores = [s[j] for s, j in zip(values, base)]
            if top5(scores) != ranks[row.qid][name]:
                raise ValueError(f"top five differ for {name}")
            if name not in distribution:
                continue
            bound = limits(values, base, row.relevant())
            edits = bound["min_edits"]
            distribution[name]["impossible" if edits is None else str(edits)] += 1
            if edits and edits > 0:
                positive, negative = bound["promote_only"], bound["suppress_only"]
                sides[name]["either" if positive and negative else "promote" if positive else
                            "suppress" if negative else "need_both"] += 1
            if name == "half":
                always += int(bound["always"])
    out = dict(n=len(test), replayed=len(test) * (len(models)+1), all_choices_succeed=always,
               min_edits=distribution, repairs_by_side=sides)
    save(ROOT / "limits.json", out)
    return out


if __name__ == "__main__":
    print(explain())
