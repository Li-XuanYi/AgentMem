"""Descriptive POPGym replay of M3 and five frozen comparators at each budget."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from popgym.envs.count_recall import CountRecallEasy


RESULTS = Path(__file__).resolve().parent / "results"
BITS = (7, 8, 9)
NAMES = ("construct", "forced", "modulo", "base", "long", "restart")
KEYS = tuple((b, name) for b in BITS for name in NAMES)
SEEDS = range(620000, 624096)
STEPS = 51


def pack(data, bits):
    """Keep answers in bytes, using two-byte destinations only for the 9-bit tables."""
    machines = data["machines"]
    if data["bits"] != bits or set(machines) != set(NAMES):
        raise ValueError(f"Unexpected budget or policy set for {bits} bits")
    size = 1 << bits
    tables = {}
    for name in NAMES:
        rows = np.asarray(machines[name])
        if (rows.shape != (size, 2, 4) or rows.dtype.kind not in "iu"
                or rows.min() < 0 or rows[:, :, :2].max() > 26
                or rows[:, :, 2:].max() >= size):
            raise ValueError(f"Invalid {bits}-bit table for {name}")
        answers = rows[:, :, :2].astype(np.uint8).tobytes()
        targets = rows[:, :, 2:].astype(np.uint16 if bits > 8 else np.uint8).tobytes()
        tables[bits, name] = answers, targets
    expected = np.asarray(machines["construct"])[:, :, [0, 1, 2, 2]]
    if not np.array_equal(expected, machines["forced"]):
        raise ValueError(f"Invalid forced-success table for {bits} bits")
    return tables


def episode(env, seed, answers, targets):
    obs = env.reset(seed=seed)[0]
    code = 0
    # Scorer-only variables. Neither the time nor the running counts index the policy.
    counts, trace, rewards = [0, 0], bytearray(), []
    correct = first_error = 0
    for t in range(1, STEPS + 1):
        v, q = obs.tolist()
        trace.extend((v, q))
        row = 4 * code + 2 * v
        action = answers[row + q]
        obs, reward, done, truncated = env.step(action)[:4]
        code = targets[row + (reward < 0)]

        counts[v] += 1
        hit = action == counts[q]
        if answers[row] + answers[row + 1] != t or reward != (1 if hit else -1) / STEPS:
            raise AssertionError(f"Invalid complement or reward for seed {seed} at step {t}")
        if done != (t == STEPS) or truncated:
            raise AssertionError(f"Invalid horizon for seed {seed} at step {t}")
        if not hit and not first_error:
            first_error = t
        correct += hit
        rewards.append(reward)
    trace.extend(obs.tolist())
    total = math.fsum(rewards)
    if abs(total - (2 * correct - STEPS) / STEPS) > 1e-14:
        raise AssertionError(f"Return mismatch for seed {seed}")
    return trace, (correct, first_error, total)


def replay_block(tables, seeds):
    policies = {key: (actions, memoryview(dest).cast("H" if key[0] == 9 else "B"))
                for key, (actions, dest) in tables.items()}
    envs = {key: CountRecallEasy() for key in KEYS}
    records = []
    try:
        for seed in seeds:
            scores, reference = {}, None
            for key in KEYS:
                trace, scores[key] = episode(envs[key], seed, *policies[key])
                if reference is None:
                    reference = trace
                elif trace != reference:
                    raise AssertionError(f"Observation mismatch for seed {seed}, {key}")
            for bits in BITS:
                if scores[bits, "construct"][1] != scores[bits, "forced"][1]:
                    raise AssertionError(f"First error mismatch for seed {seed}, {bits} bits")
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


def compare(left, right):
    pairs = list(zip(left, right, strict=True))
    changes = Counter((l[0] > r[0]) - (l[0] < r[0]) for l, r in pairs)
    fixed = sum(l[0] == STEPS > r[0] for l, r in pairs)
    broken = sum(l[0] < STEPS == r[0] for l, r in pairs)
    delta = sum(l[0] - r[0] for l, r in pairs)
    return dict(wins=changes[1], losses=changes[-1], ties=changes[0],
                fixed=fixed, broken=broken, perfect_delta=(fixed - broken) / len(pairs),
                mean_delta=2 * delta / (STEPS * len(pairs)),
                first_error_mismatches=sum(l[1] != r[1] for l, r in pairs))


def summarize(records, tables, bits):
    machines, paired = {}, {}
    left = [row[bits, "construct"] for _, row in records]
    for name in NAMES:
        scores = [row[bits, name] for _, row in records]
        hist = Counter(s[1] for s in scores)
        machines[name] = dict(
            table_bytes=sum(map(len, tables[bits, name])),
            compact_table_bits=(1 << bits) * 2 * (2 * 5 + 2 * bits),
            correct=sum(s[0] for s in scores),
            mean_return=math.fsum(s[2] for s in scores) / len(scores),
            perfect=hist[0], perfect_rate=hist[0] / len(scores),
            first_error_histogram=dict(sorted(hist.items())),
        )
        if name != "construct":
            paired[name] = compare(left, scores)
    return dict(state_bits=bits, target_dtype="uint16" if bits > 8 else "uint8",
                machines=machines, paired=paired)


def save(records, summary):
    with (RESULTS / "reentry_native.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed"] + [f"b{b}_{name}_{metric}" for b, name in KEYS
                                    for metric in ("correct", "first_error")])
        for seed, row in records:
            writer.writerow([seed] + [x for key in KEYS for x in row[key][:2]])
    (RESULTS / "reentry_native.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Use eight other seeds, no files")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if version("popgym") != "1.0.7":
        raise RuntimeError("Expected POPGym 1.0.7")
    tables, hashes = {}, {}
    for bits in BITS:
        raw = (RESULTS / f"construct_{bits}.json").read_bytes()
        hashes[bits] = hashlib.sha256(raw).hexdigest()
        tables.update(pack(json.loads(raw), bits))
    seeds = range(502000, 502008) if args.smoke else SEEDS
    records = replay(tables, seeds, min(args.jobs, len(seeds)))
    if [seed for seed, _ in records] != list(seeds):
        raise AssertionError("Missing, duplicated or reordered seeds")
    budgets = {bits: summarize(records, tables, bits) for bits in BITS}
    summary = dict(env="CountRecallEasy", popgym=version("popgym"), numpy=np.__version__,
                   first_seed=seeds[0], last_seed=seeds[-1], episodes_per_machine=len(seeds),
                   steps=STEPS, first_error="1-based, 0 for perfect", frozen_sha256=hashes,
                   direction="construct minus named comparator",
                   compact_layout="two 5-bit answers and two state addresses per (code,v)",
                   budgets=budgets)
    if not args.smoke:
        save(records, summary)
    print(f"{len(KEYS)} policies x {len(records)} paired episodes verified")
    for bits, budget in budgets.items():
        m = budget["machines"]["construct"]
        print(bits, m["mean_return"], m["perfect_rate"], budget["paired"]["forced"])


if __name__ == "__main__":
    main()
