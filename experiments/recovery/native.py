"""Replay frozen 8-bit policies on POPGym with an independent public-trace scorer."""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from popgym.envs.count_recall import CountRecallEasy


RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(610000, 614096)
PRIMARY = ("base", "one", "random")
STEPS = 51
BOOT, FLIPS = 10_000, 100_000
BOOT_SEED, FLIP_SEED = 1647, 1648


def freeze_tables(data):
    """Validate before packing. Each row stores two answers, then the two successors."""
    machines = data["machines"]
    required = {"long", "modulo", "forced", *PRIMARY}
    if data["bits"] != 8 or not required.issubset(machines):
        raise ValueError(f"Need 8-bit tables, missing {required.difference(machines)}")
    tables = {}
    for name, rows in machines.items():
        a = np.asarray(rows)
        if (a.shape != (256, 2, 4) or a.dtype.kind not in "iu" or a.min() < 0
                or a.max() > 255 or a[:, :, :2].max() > 26):
            raise ValueError(f"Invalid action or destination table for {name}")
        tables[name] = a.astype(np.uint8).tobytes()
    expected = np.asarray(machines["long"])[:, :, [0, 1, 2, 2]]
    if not np.array_equal(machines["forced"], expected):
        raise ValueError("forced must always follow the success branch of long")
    return tables


def episode(env, seed, table):
    """Only the previous byte code and current public input index the policy."""
    obs = env.reset(seed=seed)[0]
    code = 0
    # The following are scorer-only data, never passed to the policy.
    counts = [0, 0]
    trace = bytearray()
    correct = first_error = 0
    rewards = []
    for step in range(1, STEPS + 1):
        v, q = obs.tolist()
        trace.extend((v, q))
        row = (2 * code + v) * 4
        action = table[row + q]
        obs, reward, done, truncated = env.step(action)[:4]
        code = table[row + (2 if reward > 0 else 3)]

        counts[v] += 1
        hit = action == counts[q]
        if reward != (1 if hit else -1) / STEPS:
            raise AssertionError(f"Reward mismatch at seed {seed}, step {step}")
        if done != (step == STEPS) or truncated:
            raise AssertionError(f"Unexpected episode horizon at seed {seed}, step {step}")
        if not hit and first_error == 0:
            first_error = step
        correct += hit
        rewards.append(reward)
    trace.extend(obs.tolist())  # Include the final observation, which has no decision.
    total = math.fsum(rewards)
    if not math.isclose(total, (2 * correct - STEPS) / STEPS, abs_tol=1e-14):
        raise AssertionError(f"Return mismatch at seed {seed}")
    return trace, (correct, first_error, total)


def replay_block(tables, seeds):
    envs = {name: CountRecallEasy() for name in tables}
    records = []
    try:
        for seed in seeds:
            reference, scores = None, {}
            for name, table in tables.items():
                trace, scores[name] = episode(envs[name], seed, table)
                if reference is None:
                    reference = trace
                elif trace != reference:
                    raise AssertionError(f"Observation mismatch at seed {seed}, {name}")
            if scores["forced"][1] != scores["long"][1]:
                raise AssertionError(f"First error mismatch at seed {seed}")
            records.append((seed, scores))
    finally:
        for env in envs.values():
            env.close()
    return records


def replay(tables, seeds, jobs):
    if jobs == 1:
        return replay_block(tables, seeds)
    block = math.ceil(len(seeds) / jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(replay_block, tables, seeds[i:i + block])
                 for i in range(0, len(seeds), block)]
        return [record for task in tasks for record in task.result()]


def interval(delta, scale):
    """Sampling paired episodes with replacement gives multinomial bin counts."""
    values, counts = np.unique(delta, return_counts=True)
    rng = np.random.default_rng(BOOT_SEED)
    bins = rng.multinomial(delta.size, counts / delta.size, size=BOOT)
    estimates = (bins @ values) * scale / delta.size
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def sign_flip(delta):
    """Two-sided test on integer totals. For k equal magnitudes the + count is Bin(k,.5)."""
    values, counts = np.unique(np.abs(delta[delta != 0]), return_counts=True)
    rng = np.random.default_rng(FLIP_SEED)
    totals = np.zeros(FLIPS, dtype=np.int64)
    for value, count in zip(values, counts):
        totals += value * (2 * rng.binomial(count, 0.5, size=FLIPS) - count)
    extreme = np.count_nonzero(np.abs(totals) >= abs(delta.sum()))
    return (int(extreme) + 1) / (FLIPS + 1)


def paired(left, right):
    delta = left - right
    perfect = (left == STEPS).astype(int) - (right == STEPS).astype(int)
    return dict(mean_delta=float(delta.mean() * 2 / STEPS), ci95=interval(delta, 2 / STEPS),
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                ties=int((delta == 0).sum()), p=sign_flip(delta),
                fixed=int((perfect > 0).sum()), broken=int((perfect < 0).sum()),
                perfect_delta=float(perfect.mean()), perfect_ci95=interval(perfect, 1))


def summarize(records, tables):
    machines, correct = {}, {}
    for name, table in tables.items():
        scores = [s[name] for _, s in records]
        hits = correct[name] = np.array([s[0] for s in scores], dtype=np.int64)
        perfect = int((hits == STEPS).sum())
        machines[name] = dict(table_bytes=len(table), correct=int(hits.sum()),
                              mean_return=math.fsum(s[2] for s in scores) / len(scores),
                              perfect=perfect, perfect_rate=perfect / len(scores))
    pairs = {name: paired(correct["long"], hits)
             for name, hits in correct.items() if name != "long"}
    adjusted = 0.0
    for i, name in enumerate(sorted(PRIMARY, key=lambda n: pairs[n]["p"])):
        adjusted = max(adjusted, (len(PRIMARY) - i) * pairs[name]["p"])
        pairs[name]["p_holm"] = min(adjusted, 1.0)
    mismatches = sum(s["long"][1] != s["forced"][1] for _, s in records)
    return dict(machines=machines, paired=pairs, direction="long minus named comparator",
                primary=PRIMARY, steps=STEPS, first_error="1-based, 0 for perfect",
                bootstrap=BOOT, bootstrap_seed=BOOT_SEED, sign_flips=FLIPS,
                sign_flip_seed=FLIP_SEED, first_error_mismatches=mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="8 separate seeds, no output files")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if version("popgym") != "1.0.7":
        raise RuntimeError("Expected POPGym 1.0.7")
    frozen = (RESULTS / "frozen.json").read_bytes()
    tables = freeze_tables(json.loads(frozen))
    seeds = range(501000, 501008) if args.smoke else SEEDS
    records = replay(tables, seeds, min(args.jobs, len(seeds)))
    if [seed for seed, _ in records] != list(seeds):
        raise AssertionError("Missing, duplicated or reordered seeds")
    summary = summarize(records, tables)
    summary.update(bits=8, frozen_sha256=hashlib.sha256(frozen).hexdigest(),
                   popgym=version("popgym"), numpy=np.__version__, env="CountRecallEasy",
                   episodes_per_machine=len(seeds), first_seed=seeds[0], last_seed=seeds[-1])
    if not args.smoke:
        with (RESULTS / "native.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("seed", "machine", "correct", "first_error", "return"))
            for seed, scores in records:
                for name, score in scores.items():
                    writer.writerow((seed, name, *score))
        (RESULTS / "native.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(tables)} machines x {len(seeds)} matched episodes; first errors verified")
    print(json.dumps({k: summary["paired"][k] for k in PRIMARY}, indent=2))


if __name__ == "__main__":
    main()
