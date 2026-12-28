"""Post-hoc check of the four single-goal fits and failure of the late-hit equation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
import json
import os

from minigrid.utils.baby_ai_bot import BabyAIBot

from experiments.errands.world import compile_task, face, setup
from .data import OUT, STANDARD, write
from .rules import describe
from .world import play


def verify(job):
    rows, ids = job
    env = setup(STANDARD)
    counts = {k: Counter() for k in ids}
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        for row in rows:
            for k in ids:
                r = play(env, int(row["seed"]), k)
                src = "omit" if r.taken else "expert"
                assert r.called == bool(int(row["called"])) and r.cut == int(row["cut"])
                assert len(r.actions) == int(row[src + "_steps"])
                assert r.reward == float(row[src + "_reward"])
                counts[k].update(n=1, skips=int(r.taken), failures=int(not r.reward),
                                 wrong=int(r.called and r.taken != bool(row["hits"])),
                                 saved=int(row["expert_steps"]) - len(r.actions))
    env.close()
    return counts


def events(env, row):
    # Independent replay. Resolve simultaneous satisfaction using stage order.
    seed = int(row["seed"])
    obs, _ = env.reset(seed=seed)
    mission = obs["mission"]
    program, widths = compile_task(env.unwrapped.instrs)
    assert widths == (2, 2)
    bot = BabyAIBot(env)
    goals = tuple(reversed(bot.stack))
    bot.stack.remove(goals[1])
    t = 0
    prev = None
    visits = [[] for _ in goals]
    while True:
        prev = bot.replan(prev)
        if not bot.stack:
            break
        t += 1
        obs, reward, done, timeout, _ = env.step(prev)
        hit = program.matches(*face(obs))
        for i in range(4):
            if hit & (1 << i):
                visits[i].append(t)
        if done or timeout:
            break
    assert reward == float(row["omit_reward"])
    assert visits[0] and visits[1]
    switch = max(visits[0][0], visits[1][0])
    missing = [i for i in (2, 3) if not any(s >= switch for s in visits[i])]
    assert bool(missing) == (reward == 0)
    return dict(seed=seed, mission=mission, hits=visits, goals=program.targets,
                last_planned_step=t, switch=switch, missing_after_switch=missing)


def main():
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    ids = json.loads((OUT / "fit.json").read_bytes())["models"]["single"]["ids"]
    with (OUT / "paired.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["called"]]
    out = {k: Counter() for k in ids}
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        for counts in pool.map(verify, [(rows[i:i+4], ids) for i in range(0, len(rows), 4)]):
            for k in ids:
                out[k].update(counts[k])
    cases = [r for r in rows if r["called"] == "1" and not r["hits"] and
             int(r["suffix_hits"]) and float(r["omit_reward"]) == 0]
    wins = [r for r in rows if float(r["learned_reward"]) > float(r["expert_reward"])]
    longest = max(wins, key=lambda r: int(r["cut"]) - int(r["hits"].split()[-1]))
    env = setup(STANDARD)
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        examples = [events(env, r) for r in cases]
        delay = events(env, longest)
    env.close()
    rules = {str(k): {**v, "rule": describe(k)} for k,v in out.items()}
    print(rules, len(cases), delay, examples[:1])
    write(OUT / "contrast.json", dict(single=rules, longest=delay, counterexamples=examples))


if __name__ == "__main__":
    main()
