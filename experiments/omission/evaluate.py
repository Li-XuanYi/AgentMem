"""Run the frozen program and both actual continuations in unmodified tasks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import os
import sys

from experiments.errands.world import compile_task, setup

from .data import OUT, STANDARD, TEST, WORK, write
from .world import play


def measure(env, seed, program):
    expert = play(env, seed, "expert")
    _, widths = compile_task(env.unwrapped.instrs)
    learned = play(env, seed, program)
    assert learned.layout == expert.layout
    row = dict(seed=seed, layout=expert.layout, widths=widths, expert=expert.outcome(),
               learned=learned.outcome())
    if widths not in ((2, 1), (2, 2)):
        assert expert.actions == learned.actions and expert.reward == learned.reward
        return row
    omit = play(env, seed, "omit", collect=True)
    hand = play(env, seed, "hand")
    assert hand.layout == expert.layout == omit.layout
    t = omit.cut
    for path in (hand, omit, learned):
        assert path.called == omit.called and path.cut == t
        assert path.actions[:t] == expert.actions[:t]
    if not omit.called:
        assert (omit.actions, omit.reward) == (expert.actions, expert.reward)
    hits = [i for i in omit.hits if i <= t]
    assert hand.taken == (omit.called and bool(hits))
    assert learned.taken == (omit.called and bool((omit.prefix >> program) & 1))
    for path in (hand, learned):
        expected = omit if path.taken else expert
        assert path.actions == expected.actions and path.reward == expected.reward
    row.update(cut=t, called=omit.called, hits=hits, later=sum(i > t for i in omit.hits),
               prefix=omit.prefix, skip=learned.taken, hand=hand.outcome(),
               omit=omit.outcome(), empty=omit.empty,
               hand_identical=learned.actions == hand.actions)
    return row


def batch(first, program):
    env = setup(STANDARD)
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        rows = [measure(env, seed, program) for seed in range(first, first + 8)]
    env.close()
    write(WORK / f"{first}.json", dict(program=program, rows=rows))


def load(program):
    rows = []
    for i in TEST[::8]:
        b = json.loads((WORK / f"{i}.json").read_bytes())
        assert b["program"] == program
        rows.extend(b["rows"])
    assert [r["seed"] for r in rows] == list(TEST)
    return rows


def main(dev):
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    model = json.loads((OUT / "fit.json").read_bytes())["models"]["whole"]
    seeds = range(10000, 10064) if dev else TEST
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        jobs = [pool.submit(batch, s, model["program"]) for s in seeds[::8]]
        for n, job in enumerate(as_completed(jobs), 1):
            job.result()
            if n % 16 == 0 or n == len(jobs):
                print(n, len(jobs), flush=True)


if __name__ == "__main__":
    main("--dev" in sys.argv)
