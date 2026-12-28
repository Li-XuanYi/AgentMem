"""Blinded cost audit. No keep-arm data are collected by these workers."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
import json
import os

from .collect import OUT, save
from .learn import RULES, VERBS, _choose, _loss
from .probe import prefix
from .world import VERBS as TYPES, SMALL, parse, run, setup


def batch(start):
    env = setup(SMALL)
    rows, cost = [], 0
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        for seed in range(start, start+16):
            env.reset(seed=seed)
            first = parse(env.unwrapped.instrs)
            if not first:
                continue
            expert = run(env, seed, screen=True)
            cost += len(expert.actions)
            for (op, same), (m, seq) in expert.opportunities.items():
                a = run(env, seed, skip=True, probe=(m, seq))
                s = run(env, seed, skip=True, probe=(m, (env.unwrapped.actions.done,) * 2))

                def valid(r):
                    return bool(r.signature and len(r.probes) == 2 and not r.error
                                and r.probes[0][0] == r.probes[1][0])

                clean = (valid(a) and valid(s) and a.original == s.original
                         and a.signature == s.signature and a.cut == s.cut
                         and a.actions[:m] == s.actions[:m]
                         and prefix(a.actions[m+2:], s.actions[m+2:]))
                rows.append(dict(seed=seed, op=op, same=same, verb=TYPES[type(first.instr_b)],
                                 clean=clean, single=valid(a), active_skip=a.cost(), sham_skip=s.cost()))
    env.close()
    return rows, cost


def main():
    rows, screen = [], 0
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, (part, cost) in enumerate(pool.map(batch, range(550000, 556144, 16)), 1):
            rows.extend(part)
            screen += cost
            if not i % 64:
                print(i * 16, flush=True)
    data = dict(screen=screen, queries=len(rows), models={}, steps={}, accepted={})
    for method in ("single", "independent", "paired"):
        tag = "single" if method == "single" else "clean"
        arms = ["active_skip"] if tag == "single" else ["active_skip", "sham_skip"]
        data["steps"][method] = sum(r[k]["steps"] for r in rows for k in arms)
        data["accepted"][method] = sum(r[tag] for r in rows)
        data["models"][method] = {}
        for verb in VERBS:
            items = [r for r in rows if r[tag] and r["verb"] == verb]
            data["models"][method][verb] = _choose(
                {rule: _loss(method, items, rule) for rule in RULES})
    # Access the four-arm archive only after all rules are frozen.
    with (OUT / "train_pairs.csv").open(encoding="utf8") as f:
        original = list(csv.DictReader(f))
    for row, saved in zip(rows, original, strict=True):
        assert (row["seed"], row["op"], str(row["same"])) == (
            int(saved["seed"]), saved["op"], saved["same"])
        for k in ("active_skip", "sham_skip"):
            for field in ("reward", "steps", "mask", "success"):
                assert row[k][field] == float(saved[k + "_" + field])
    data["different_screen"] = {tag: sum(str(r[tag]) != s["clean"] for r, s in zip(rows, original))
                                for tag in ("clean", "single")}
    data["old_models"] = json.loads((OUT / "train_model.json").read_text(encoding="utf8"))["models"]
    save("train_blind", data)
    print(data)


if __name__ == "__main__":
    main()
