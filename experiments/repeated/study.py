"""Direct and projected SAT on identical outcomes. Use --out for a fresh audit."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from experiments.obligations import expert, game
from .sat import solve
from .project import inspect, shrink

HERE = Path(__file__).parent
OLD = HERE.parent / "obligations/results/proofs.json"


def original(rows, blocks, old):
    colors = old["adaptive"]["colors"]
    assert len(blocks) == len(colors)
    return [sum(b for i,b in enumerate(blocks) if colors[i] == j)
            for j in range(old["adaptive"]["high"])]


def run(out):
    proofs = json.loads(OLD.read_text("utf8"))
    results, cuts = [], {}
    for label,planner in (("optimum",expert), ("registered",game)):
        paths = planner.baseline()[1]
        for d in range(12, 6, -1):
            rows, scripts, worlds, names, blocks = game.cut(paths,d)
            groups = original(rows, blocks, proofs[label]["depths"][d-1])
            if d >= 10:
                widths = {12:[5,8], 11:[6,8], 10:[6,7,8] if label=="optimum" else [8,9]}[d]
            else:
                widths = [6,7,8] if d == 7 else [8]
            entry = dict(prefix=label, depth=d, first=len(groups), histories=len(blocks))
            if d <= 10 and len(groups) <= 8:
                entry.update(inspect(rows, groups))
            if len(groups) <= 8:
                frozen = solve(rows, groups, 8, limit=10000)
                if "program" in frozen:
                    p = frozen["program"]
                    p["codes"] = [p["codes"][next(i for i,g in enumerate(groups) if g & b)]
                                  for b in blocks]
                entry["frozen"] = frozen
            for k in widths:
                direct = solve(rows,blocks,k)
                row = dict(**entry, k=k, direct=direct)
                if d <= 10 and k == 8 and len(groups) <= k:
                    start = perf_counter()
                    cut = shrink(rows,groups,k)
                    elapsed = perf_counter()-start
                    if cut:
                        cuts[label+str(d)] = cut
                        projected = solve(rows,blocks,k, projected=cut["components"])
                        projected["reduction_seconds"] = round(elapsed,4)
                        row["projected"] = projected
                if d == 10 and label == "optimum" and k >= 7:
                    row["six_first"] = solve(rows,blocks,k,first=6)
                print(label,d,k,[(s,x["status"],x["conflicts"])
                                 for s,x in row.items() if isinstance(x,dict)],flush=True)
                results.append(row)
                (out/"search.json").write_text(json.dumps(results)+"\n","utf8")
                (out/"cuts.json").write_text(json.dumps(cuts)+"\n","utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results")
    out = parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    run(out)
