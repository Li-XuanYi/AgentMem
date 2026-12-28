"""Second fixed seed block. Reuse requires identity on every possible live state."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import os
import time

from .run import WIDTH, WORK, save

SEEDS = range(520000, 526144)


def pair(env, seed):
    from experiments.errands.world import run, split
    from .checks import guard
    from .plans import indices
    from .simulation import execute
    from .storage import machine
    base = run(env, seed, "ledger")
    task = base.program
    _, out, _, _ = machine(task, "promise")
    arms = {"ledger": base}
    functions = {"ledger": tuple(indices(s)[0] for s in out),
                 "promise": tuple(out.values()),
                 "guard": tuple(guard(task, s, None)[0] for s in out)}
    reused = []
    for name in ("promise", "guard"):
        source = next((k for k in arms if functions[k] == functions[name]), None)
        if source and seed % 32 != 0:
            arms[name] = arms[source]
            reused.append(name)
        else:
            args = {"pick": guard} if name == "guard" else {}
            actual, _ = execute(env, seed, name, **args)
            assert actual.start == base.start
            if source:
                assert arms[source].actions == actual.actions and arms[source].reward == actual.reward
            arms[name] = actual
    return dict(seed=seed, widths=base.widths, targets=task.targets, layout=base.start,
                arms={k:dict(**v.public(), ran=k not in reused, vs_plan=split(v, arms["promise"]),
                             vs_g1=split(v, base)) for k,v in arms.items()})


def worker(start):
    from experiments.errands.world import setup
    env = setup("BabyAI-GoToSeq-v0")
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        rows = [pair(env, s) for s in range(start, start+WIDTH)]
    env.close()
    save(WORK / f"rep{start}.json", rows)


def collect():
    rows = []
    for start in SEEDS[::WIDTH]:
        rows.extend(json.loads((WORK / f"rep{start}.json").read_bytes()))
    assert [r["seed"] for r in rows] == list(SEEDS)
    return rows


if __name__ == "__main__":
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    t = time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        jobs = [pool.submit(worker, s) for s in SEEDS[::WIDTH]]
        for i, f in enumerate(as_completed(jobs), 1):
            f.result()
            if i % 64 == 0:
                print(i, len(jobs), round(time.monotonic()-t, 1), flush=True)
