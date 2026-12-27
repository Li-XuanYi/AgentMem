"""Post hoc upper bounds for M2. Uses relevance labels for diagnosis only."""
import json
from pathlib import Path

import numpy as np

from . import benchmark, bridge, run

HERE = Path(__file__).resolve().parent


def limits(gold, pool, reachable, proposal):
    """Relax the fixed intervention step by step. Include unchanged RRF throughout."""
    prefix = set(pool[:4])
    missing = gold - prefix
    base = gold <= set(pool[:5])
    policy = gold <= set(proposal)
    access = set(pool[5:20]) & reachable
    return dict(rrf=base, proposed=policy, ideal_accept=base or policy,
                reachable_fifth=base or (len(missing) == 1 and missing <= access),
                any_fifth=base or (len(missing) == 1 and missing <= set(pool[5:20])),
                any_five=len(gold) <= 5 and gold <= set(pool[:20]))


def main():
    cache = Path(".aris/pilot35m")
    dense = run.read(Path(".aris/pilot35dense/scores.json"))
    lexical = run.read(cache / "lexical.json")["scores"]
    summary = run.read(cache / "summary.json")
    predicted = run.read(cache / "predictions.json")
    _, test, _ = benchmark.split(run.read(Path(".aris/longmemeval/longmemeval_s_cleaned.json")))
    rows = []
    for ex in test:
        q = ex.qid
        rel = run.fuse(np.array(lexical[q]), np.array(dense[q]))
        pool = np.argsort(rel)[::-1][:20].tolist()
        graph = bridge.write(ex.docs, ex.dates, summary["M2"]["model"])["M2"]
        proposal = bridge.promote(graph, pool, rel / rel.max())
        ranks = predicted[q]["ranks"]
        if proposal != ranks["M2"] or pool[:5] != ranks["rrf"]:
            raise ValueError("Diagnostic must match the recorded rankings")
        reached = set(map(int, graph[pool[:5]]["to"].ravel())) - {bridge.MISSING}
        row = limits(ex.relevant(), pool, reached, proposal)
        row["minilm"] = ex.relevant() <= set(ranks["minilm"])
        rows.append(row)
    report = dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in rows[0]})
    for k in ("ideal_accept", "reachable_fifth", "any_fifth", "any_five"):
        report[k + "_vs_minilm"] = benchmark.paired(
            [int(r[k]) for r in rows], [int(r["minilm"]) for r in rows], benchmark.clusters(test))
    print(json.dumps(report, indent=2))
    run.save(HERE / "ceilings.json", report)


if __name__ == "__main__":
    main()
