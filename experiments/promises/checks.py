"""Check navigation identity on every seed and separate dispatch from credit."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import os

from experiments.errands.world import run, setup

from .plans import finish, guarantees, indices, select
from .run import WORK, TEST, WIDTH, save
from .simulation import execute
from .storage import machine


def guard(task, state, mode):
    seq = select(task, state, "unsafe")
    if task.advance(state, guarantees(task)[seq[0]]) == state:
        return indices(state)
    return seq


def check(env, seed):
    base = run(env, seed, "ledger")
    one, _ = execute(env, seed, "ledger")
    assert base.start == one.start
    assert one.actions == base.actions and base.reward == one.reward, seed
    task = base.program
    _, outputs, _, _ = machine(task, "ledger")
    bad = [s for s in outputs if finish(task, s, select(task, s, "unsafe"))]
    actions = [s for s in outputs if guard(task, s, None)[0] != select(task, s, "promise")[0]]
    initial = task.start in bad
    first = next((i for i,s in enumerate(base.before) if s in bad), -1)
    ran = bool(bad or actions)
    if ran:
        selected, _ = execute(env, seed, "guard", pick=guard)
        promised, _ = execute(env, seed, "promise")
        assert base.start == promised.start == selected.start
        if not actions:
            assert selected.actions == promised.actions and selected.reward == promised.reward
        extra = dict(guard=selected.public(), same=selected.actions == promised.actions)
    else:
        extra = {}
    return dict(seed=seed, layout=one.start, steps=len(one.actions), initial=initial,
                first=first, invalid=bad, disagreements=actions, **extra)


def worker(start):
    env = setup("BabyAI-GoToSeq-v0")
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        rows = [check(env, seed) for seed in range(start, start+WIDTH)]
    env.close()
    save(WORK / f"checks{start}.json", rows)


if __name__ == "__main__":
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        jobs = [pool.submit(worker, s) for s in TEST[::WIDTH]]
        for i, f in enumerate(as_completed(jobs), 1):
            f.result()
            if i % 48 == 0:
                print(i, len(jobs), flush=True)
