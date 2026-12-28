"""Post-hoc sensitivity using M2's frozen 8-bit reward-independent controller."""

import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from zipfile import ZipFile

import numpy as np

from experiments.recovery import native, reentry_native as m3
from .count import ARCHIVE, N, PREFIX, RESULTS, SHA256, STEPS, ReplayShuffle, load, paired, tables, teacher


def frozen():
    raw = (native.RESULTS / "frozen.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != json.loads((native.RESULTS / "native.json").read_bytes())["frozen_sha256"]:
        raise ValueError("changed M2 machines")
    packed = native.freeze_tables(json.loads(raw))["nofeedback"]
    rows = np.frombuffer(packed, dtype=np.uint8).reshape(256, 2, 4)
    if not np.array_equal(rows[:, :, 2], rows[:, :, 3]):
        raise ValueError("M2 destinations depend on feedback")
    return rows[:, :, :3].tolist(), sha


def episode(env, policy):
    obs = env.reset()[0]
    code = correct = first = 0
    counts, trace = [0, 0], bytearray()
    for t in range(1, STEPS + 1):
        value, query = obs.tolist()
        trace.extend((value, query))
        row = policy[code][value]
        action, code = row[query], row[2]  # State already updated before the reward.
        obs, reward, done, truncated, _ = env.step(action)
        counts[value] += 1
        hit = action == counts[query]
        if reward != (1 if hit else -1) / STEPS or done != (t == STEPS) or truncated:
            raise AssertionError(f"native score or horizon mismatch at {t}")
        correct += hit
        if not hit and not first:
            first = t
    trace.extend(obs.tolist())
    return trace, (correct, first)


def replay(archive, rows, policy):
    construct = tables()[0]["b8_construct"]
    env = m3.CountRecallEasy()
    try:
        for i, row in enumerate(rows):
            stream, actions, rewards = load(archive, f"{PREFIX}train_data_{i}.npz")
            rng = ReplayShuffle(env.deck_idx_type, stream)
            env.np_random = rng
            rng.rewind()
            recorded = teacher(env, stream, actions, rewards)
            rng.rewind()
            reference, score = m3.episode(env, None, *construct)
            rng.rewind()
            trace, blind = episode(env, policy)
            if reference != stream.tobytes() or trace != reference or int(row["file_id"]) != i:
                raise AssertionError(f"input mismatch at file {i}")
            for name, result in (("teacher", recorded), ("b8_construct", score[:2])):
                if result != (int(row[f"{name}_correct"]), int(row[f"{name}_first_error"])):
                    raise AssertionError(f"main replay mismatch at file {i} for {name}")
            yield blind, recorded, score[:2]
    finally:
        env.close()


def main():
    if version("popgym") != "1.0.7":
        raise RuntimeError("Expected POPGym 1.0.7")
    policy, sha = frozen()
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("archive hash mismatch")
    source = RESULTS / "count.csv"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != json.loads((RESULTS / "count.json").read_bytes())["csv_sha256"]:
        raise ValueError("main scores hash mismatch")
    with source.open(encoding="utf-8", newline="") as f, ZipFile(ARCHIVE) as archive:
        rows = list(csv.DictReader(f))
        if len(rows) != N:
            raise ValueError("incomplete main replay")
        blind, recorded, construct = zip(*replay(archive, rows, policy), strict=True)
    path = RESULTS / "nofeedback.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_id", "correct", "first_error"])
        writer.writerows((i, *pair) for i, pair in enumerate(blind))
    correct = sum(h for h, _ in blind)
    hist = Counter(e for _, e in blind)
    summary = dict(analysis="post hoc", direction="M2 nofeedback minus comparator",
                   archive_sha256=SHA256, frozen_sha256=sha, count_csv_sha256=source_hash,
                   csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   popgym=version("popgym"), numpy=np.__version__, bits=8,
                   identical_destinations=512, n=N, steps=STEPS, correct=correct,
                   first_error_histogram=dict(sorted(hist.items())),
                   perfect=hist[0], perfect_rate=hist[0] / N, mean_return=2 * correct / (N * STEPS) - 1,
                   bootstrap=native.BOOT, bootstrap_seed=native.BOOT_SEED,
                   vs_teacher=paired(blind, recorded), vs_construct=paired(blind, construct))
    (RESULTS / "nofeedback.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(summary)


if __name__ == "__main__":
    main()
