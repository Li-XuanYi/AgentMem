"""Run actual Memory-RL step/reset calls. Use only the pinned external environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import io
import itertools
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from .policy import Learner, METHODS, Signature


ENV_DIGEST = "f14c10cb5f3e39e76c355817ae2f1dab10f146e6a2f99842ffd4fe8a6d3c6527"
HERE = Path(__file__).resolve().parent
CHECKPOINTS = (16, 32, 64, 128, 256)


def load_env():
    path = Path(os.environ.get("MEMORY_RL_TMAZE", ".aris/tmaze36/envs/tmaze.py"))
    if sha256(path.read_bytes()).hexdigest() != ENV_DIGEST:
        raise ValueError("Expected the original Memory-RL TMaze")
    spec = importlib.util.spec_from_file_location("memory_rl_tmaze", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create(module, length, active):
    kind = module.TMazeClassicActive if active else module.TMazeClassicPassive
    with redirect_stdout(io.StringIO()):
        return kind(corridor_length=length, penalty=-1. / length, distract_reward=0.)


def mapping(seed, permuted):
    rng = random.Random(seed)
    acts = list(range(4))
    labels = list(range(9))
    if permuted:
        rng.shuffle(acts)
        rng.shuffle(labels)
    return acts, dict(zip(itertools.product(range(-1, 2), repeat=2), labels))


def episode(env, maps, path, decide, seed):
    # Reproducible target streams. Seeds and the map never enter the learned policy.
    np.random.seed(seed)
    actions, encode = maps
    obs = env.reset()
    current = encode[tuple(obs.tolist())]
    state = Signature(current)
    total = 0.
    steps = 0
    suffix, key = None, ()
    u, v = divmod(path, 4)
    move = u
    while True:
        obs, last, done, _ = env.step(actions[move])
        steps += 1
        total += last
        if done:
            break
        if suffix is None:
            move = v
            token = encode[tuple(obs.tolist())]
            # The stream is ordered. The environment signals the end after the last action.
            candidate = state.transition(token)
            if candidate is not None:
                key = candidate
                move = suffix = decide(candidate)
    if last not in (0., 1.):
        raise ValueError("Expected a terminal binary reward")
    return key, suffix, last, total, steps


def evaluate(env, maps, learner):
    path, classes, fallback = learner.deploy()
    def choose(key):
        return next((a for a, keys in classes.items() if learner.key(key) in keys), fallback)
    # Seeds 0 and 1 give opposite outcomes of np.random.choice([-1, 1]) on reset.
    rows = [episode(env, maps, path, choose, token) for token in (0, 1)]
    success = sum(x[2] for x in rows) / 2
    gain = sum(x[3] for x in rows) / 2
    return dict(value=gain, terminal=success, path=path, groups=len(classes),
                observations=len(set(x[0] for x in rows)), different=rows[0][1] != rows[1][1],
                eval_steps=sum(x[4] for x in rows),
                policy_bytes=len(json.dumps([path, classes, fallback], separators=(",", ":")).encode()))


def run_one(seed, permuted, active, envs, method):
    maps = mapping(seed, permuted)
    train = envs[250]
    agent = Learner(method, seed+20000)
    record, steps, net, hits = {}, 0, 0., 0
    choices, counts = [], [0] * 16
    begin = time.perf_counter()
    for t in range(1, max(CHECKPOINTS) + 1):
        path, moves = agent.choose()
        decision = lambda symbols: agent.decision(path, moves, symbols)
        outcome = episode(train, maps, path, decision, seed * 10000 + t)
        key, a, last, total, used = outcome
        agent.update(path, key, a, last, total)
        steps += used
        net += total
        hits += int(last)
        choices.append(path)
        counts[path] += 1
        if t in CHECKPOINTS:
            record[t] = evaluate(train, maps, agent)
    code = json.dumps([vars_table(table) for table in agent.tables], separators=(",", ":"))
    result = dict(checkpoints=record, primary=sum(r["value"] for r in record.values())/len(record),
                  train_return=net, steps=steps, train_terminal=hits, visits=counts,
                  elapsed=time.perf_counter()-begin, table_bytes=len(code.encode()),
                  deployment_variants=len(agent.tables[agent.deploy()[0]].data),
                  active_paths=len(agent.active), option_sequence=bytes(choices).hex())
    if active:
        result["transfer"] = {n: evaluate(envs[n], maps, agent) for n in (50, 500)}
        # Evaluation only. The learning code is never told which primitive obtains the cue.
        acts = maps[0]
        result["lookups"] = sum(acts[p // 4] == 2 for p in choices)
        result["final_lookup"] = acts[record[256]["path"] // 4] == 2
    return result


def vars_table(row):
    return [row.count, row.inactive, row.previous,
            [[key, [[c.n, c.hits, c.costs] for c in cs]] for key, cs in row.data.items()]]


def job(settings):
    seed, permuted, active, methods = settings
    module = load_env()
    envs = {n: create(module, n, active) for n in ((50, 250, 500) if active else (250,))}
    return {"seed": seed, "permuted": permuted, "active": active,
            "methods": {m: run_one(seed, permuted, active, envs, m) for m in methods}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path(".aris/r36/records.json"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings = [(s, True, True, METHODS) for s in range(100, 132)]
    settings += [(s, True, False, METHODS) for s in range(100, 132)]
    settings += [(s, False, True, METHODS) for s in range(100, 110)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = []
        for result in pool.map(job, settings):
            runs.append(result)
            if len(runs) % 10 == 0:
                print(len(runs), "runs", round(time.perf_counter()-started, 2), flush=True)
    args.out.write_text(json.dumps(runs, separators=(",", ":")), encoding="utf-8")
    print("complete", len(runs), len(METHODS), round(time.perf_counter()-started, 2))


if __name__ == "__main__":
    main()
