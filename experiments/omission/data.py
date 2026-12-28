"""Training and development data, gathered in seed order."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

from experiments.errands.world import compile_task, setup
from .world import play

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
WORK = HERE.parents[1] / ".aris" / "omit44"
SMALL = "BabyAI-GoToSeqS5R2-v0"
STANDARD = "BabyAI-GoToSeq-v0"
POOLS = {(2, 1): "later", (2,): "pair", (1,): "single"}
TEST = range(491000, 493048)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def training(env, seed, pool):
    single = pool == "single"
    p = play(env, seed, "expert" if single else "omit", probe=not single, collect=True)
    e = p if single else play(env, seed, "expert", collect=True)
    assert e.layout == p.layout and p.actions[:p.cut] == e.actions[:p.cut]
    if not p.called:
        assert (p.actions, p.reward) == (e.actions, e.reward)
    return dict(seed=seed, pool=pool, cut=p.cut, called=p.called, probe=p.outcome(),
                expert=e.outcome(), hits=p.hits, empty=p.empty, end=p.end, expert_end=e.end,
                prefix=p.prefix, before=p.before)


def batch(job):
    start, stop, active = job
    env = setup(SMALL)
    rows = []
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        for seed in range(start, stop):
            env.reset(seed=seed)
            _, widths = compile_task(env.unwrapped.instrs)
            pool = POOLS.get(widths)
            if pool in active:
                rows.append(training(env, seed, pool))
    env.close()
    return rows


def main(dev=False):
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    count = 8 if dev else 512
    start, stop = (10000, 11000) if dev else (481000, 490000)
    pools = {k: [] for k in POOLS.values()}
    spent = {"screen": 0, "branches": 0, "steps": 0,
             "by_pool": {k: dict(screen=0, branches=0, steps=0) for k in pools}}
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as workers:
        while start < stop:
            active = [k for k, v in pools.items() if len(v) < count]
            if not active:
                break
            end = min(start + (128 if dev else 512), stop)
            jobs = [(s, min(end, s + 16), active) for s in range(start, end, 16)]
            for result in workers.map(batch, jobs):
                for r in result:
                    bucket = pools[r["pool"]]
                    branches = ["probe"] if r["pool"] == "single" else ["probe", "expert"]
                    for entry in (spent, spent["by_pool"][r["pool"]]):
                        entry["branches"] += len(branches)
                        entry["steps"] += sum(r[k]["steps"] for k in branches)
                    if len(bucket) < count:
                        bucket.append(r)
            spent["screen"] += end - start
            for pool in active:
                spent["by_pool"][pool]["screen"] += end - start
            start = end
            print(start, {k: len(v) for k, v in pools.items()}, flush=True)
    assert all(len(v) == count for v in pools.values())
    write(WORK / ("dev.json" if dev else "train.json"), dict(pools=pools, spent=spent))


if __name__ == "__main__":
    main("--dev" in sys.argv)
