"""Train and evaluate with disjoint seed blocks. Workers return deterministic summaries."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
import json
import os
from pathlib import Path
import sys

from .contrast import summarize
from .learn import fit, FULL, RULES
from .probe import quartet
from .world import LARGE, SMALL, VISIT, VERBS, parse, run, setup

SETS = {"train": (SMALL, 550000, 6144), "boss": (LARGE, 560000, 3072),
        "visit": (VISIT, 570000, 3072), "dev": (SMALL, 100, 200)}
OUT = Path(__file__).parent / "results"


def save(key, data):
    (OUT / (key + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True)
                                      + "\n", encoding="utf8", newline="\n")


def table(key, rows):
    with (OUT / (key + ".csv")).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def flat(row):
    out = {k: v for k, v in row.items() if k not in FULL}
    for name in FULL:
        out.update({name + "_" + k: v for k, v in row[name].items()})
    return out


def batch(task):
    label, start, count = task
    env = setup(SETS[label][0])
    rows, best, ordinary, single = [], {}, [], []
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        for seed in range(start, start + count):
            env.reset(seed=seed)
            root = env.unwrapped.instrs
            first = parse(root)
            if label in ("train", "dev"):
                if type(root) in VERBS and root.desc.loc is None:
                    q = run(env, seed, single=True)
                    loss = {str(i): int(not q.reward or not (i & q.events[-1])
                                         or any(i & z for z in q.events[:-1]))
                            for i in RULES}
                    single.append(dict(verb=VERBS[type(root)], steps=len(q.actions), loss=loss))
                if first is None:
                    continue
            expert = run(env, seed, screen=True)
            if label in ("boss", "visit"):
                from .transfer import natural
                ordinary.append(natural(env, seed, expert, first))
            else:
                ordinary.append(expert.cost())
            if first is None:
                continue
            verb = VERBS[type(first.instr_b)]
            for (op, same), (moment, seq) in expert.opportunities.items():
                row, evidence = quartet(env, seed, verb, op, same, moment, seq)
                rows.append(row)
                if evidence and row["isolated"]:
                    if verb not in best or best[verb]["row"]["gap"] < row["gap"]:
                        best[verb] = evidence
    env.close()
    return rows, best, ordinary, single


def demos(single):
    models, losses = {}, {}
    for verb in VERBS.values():
        group = [x for x in single if x["verb"] == verb]
        scores = {i: sum(x["loss"][str(i)] for x in group) for i in RULES}
        opt = [i for i, score in scores.items() if score == min(scores.values())]
        models[verb] = opt[0] if len(opt) == 1 else 0
        losses[verb] = dict(n=len(group), mismatches=scores)
    return dict(model=models, losses=losses, steps=sum(x["steps"] for x in single))


def main(label):
    global OUT
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    if label == "dev":
        OUT = Path(".aris/loops47/dev")
    OUT.mkdir(parents=True, exist_ok=True)
    level, first, size = SETS[label]
    stride = 8
    jobs = [(label, s, min(stride, first+size-s)) for s in range(first, first+size, stride)]
    rows, best, ordinary, demo = [], {}, [], []
    with ProcessPoolExecutor(max_workers=int(os.getenv("AGENTMEM_WORKERS", "8"))) as workers:
        for n, (r, examples, normal, solos) in enumerate(workers.map(batch, jobs), 1):
            rows.extend(r)
            ordinary.extend(normal)
            demo.extend(solos)
            for key, ex in examples.items():
                if key not in best or best[key]["row"]["gap"] < ex["row"]["gap"]:
                    best[key] = ex
            if n % 32 == 0 or n == len(jobs):
                print(label, min(n*stride, size), len(rows), flush=True)
    prefix = label + "_"
    table(prefix + "pairs", [flat(row) for row in rows])
    save(prefix + "longest", best)
    summary = dict(level=level, screened=size, measured=len(ordinary),
                   opportunities=len({r["seed"] for r in rows}),
                   pairs=summarize(rows), isolated=summarize([r for r in rows if r["isolated"]]),
                   query_steps=sum(r[k]["steps"] for r in rows for k in FULL),
                   errors=sum(bool(r[k]["error"]) for r in rows for k in FULL),
                   unmatched=sum(not r["matched"] for r in rows),
                   unequal=sum(not r["equal"] for r in rows))
    if label in ("train", "dev"):
        model = fit(rows)
        model["demos"] = demos(demo)
        model["models"]["demos"] = model["demos"]["model"]
        model["screen_steps"] = sum(r["steps"] for r in ordinary)
        save(prefix + "model", model)
        print(model["models"])
    else:
        from .transfer import report
        table(prefix + "native", ordinary)
        summary["native"] = report(ordinary)
    save(prefix + "summary", summary)
    print(summary["pairs"]["clean_same"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
