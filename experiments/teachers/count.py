"""Replay frozen CountRecallEasy tables on the archived teacher's paired inputs."""

import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.recovery import native, reentry_native as m3


ARCHIVE = Path(".aris/s50/POPGym.zip")
SHA256 = "29a763f4441e69388ff8022d3f3600c58270efe93bafbc462354cb2cb1cbb8de"
PREFIX = "POPGym/popgym-CountRecallEasy-v0/"
RESULTS = Path(__file__).resolve().parent / "results"
N = 3000
STEPS = m3.STEPS
CONTROLS = ("forced", "base", "long")


def tables():
    """Use the original M3 validation and check all three files against its manifest."""
    hashes = json.loads((m3.RESULTS / "reentry_native.json").read_bytes())["frozen_sha256"]
    policies = {}
    for bits in m3.BITS:
        raw = (m3.RESULTS / f"construct_{bits}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[str(bits)]:
            raise ValueError(f"changed {bits}-bit table")
        packed = m3.pack(json.loads(raw), bits)
        for name in ("construct", *CONTROLS):
            answers, destinations = packed[bits, name]
            targets = memoryview(destinations).cast("H" if bits == 9 else "B")
            policies[f"b{bits}_{name}"] = answers, targets
    return policies, hashes


class ReplayShuffle(np.random.Generator):
    """Supply two valid deck permutations to POPGym via Gymnasium's RNG interface."""

    def __init__(self, colors, stream):
        super().__init__(np.random.PCG64(0))
        self.orders = []
        for column in stream.T:
            order = np.empty(len(column), dtype=int)
            for color in (0, 1):
                order[column == color] = np.flatnonzero(colors == color)
            self.orders.append(order[::-1])  # Deck.deal takes from the end.

    def shuffle(self, x, axis=0):
        x[:] = next(self.pending)

    def rewind(self):
        self.pending = iter(self.orders)


def load(archive, path):
    with archive.open(path) as f, np.load(f, allow_pickle=False) as data:
        obs, actions, rewards, done = (data[k] for k in ("obs", "action", "reward", "done"))
    if (obs.shape != (STEPS, 1, 2) or obs.dtype.kind not in "iu" or
            not np.isin(obs, (0, 1)).all() or actions.dtype.kind not in "iu" or
            any(a.shape != (STEPS,) for a in (actions, rewards, done)) or
            actions.min() < 0 or actions.max() > 26 or
            not np.array_equal(done, np.arange(STEPS) == STEPS - 1)):
        raise ValueError(f"invalid trajectory in {path}")
    tail = 26 - obs[:, 0].sum(axis=0, dtype=np.int64)
    if not np.isin(tail, (0, 1)).all():
        raise ValueError(f"unbalanced decks in {path}")
    stream = np.vstack((obs[:, 0], tail)).astype(np.uint8)
    return stream, actions.tolist(), rewards.tolist()


def teacher(env, stream, actions, rewards):
    """Check archived rewards with both the native step and independent prefix counts."""
    obs = env.reset()[0]
    counts, correct, first = [0, 0], 0, 0
    for t, (action, expected) in enumerate(zip(actions, rewards, strict=True), 1):
        v, q = obs.tolist()
        if (v, q) != tuple(stream[t - 1]):
            raise AssertionError(f"teacher input mismatch at {t}")
        counts[v] += 1
        hit = action == counts[q]
        obs, reward, done, truncated, _ = env.step(action)
        if reward != expected or reward != (1 if hit else -1) / STEPS:
            raise AssertionError(f"teacher reward mismatch at {t}")
        if done != (t == STEPS) or truncated:
            raise AssertionError(f"teacher horizon mismatch at {t}")
        correct += hit
        if not hit and not first:
            first = t
    if not np.array_equal(obs, stream[-1]):
        raise AssertionError("terminal observation mismatch")
    return correct, first


def replay(archive, policies):
    members = [f"{PREFIX}train_data_{i}.npz" for i in range(N)]
    if Counter(f for f in archive.namelist() if f.startswith(PREFIX) and f.endswith(".npz")) != Counter(members):
        raise ValueError("unexpected archive members")
    records, seen = [], {}
    env = m3.CountRecallEasy()
    try:
        for i, path in enumerate(members):
            stream, actions, rewards = load(archive, path)
            key = stream.tobytes()
            rng = ReplayShuffle(env.deck_idx_type, stream)
            env.np_random = rng
            rng.rewind()
            scores = {"teacher": teacher(env, stream, actions, rewards)}
            for name, policy in policies.items():
                rng.rewind()
                # The frozen evaluator indexes only by state, current input and own hit bit.
                trace, score = m3.episode(env, None, *policy)
                if trace != key:
                    raise AssertionError(f"input mismatch for {i}, {name}")
                scores[name] = score[:2]
            for b in m3.BITS:
                if scores[f"b{b}_construct"][1] != scores[f"b{b}_forced"][1]:
                    raise AssertionError(f"first error mismatch for {i}, {b} bits")
            records.append((i, seen.setdefault(key, i), scores))
    finally:
        env.close()
    return records


def paired(left, right):
    stats = m3.compare(left, right)
    delta = np.array([a[0] - b[0] for a, b in zip(left, right, strict=True)])
    stats["ci95"] = native.interval(delta, 2 / STEPS)
    return stats


def summarize(records):
    scores = {name: [row[name] for _, _, row in records] for name in records[0][2]}
    machines = {}
    for name, pairs in scores.items():
        correct = sum(hits for hits, _ in pairs)
        hist = Counter(first for _, first in pairs)
        machines[name] = dict(correct=correct, mean_return=2 * correct / (STEPS * len(pairs)) - 1,
                              perfect=hist[0], perfect_rate=hist[0] / len(pairs),
                              first_error_histogram=dict(sorted(hist.items())))
    vs_teacher = {name: paired(rows, scores["teacher"]) for name, rows in scores.items()
                  if name != "teacher"}
    controls = {b: {c: paired(scores[f"b{b}_construct"], scores[f"b{b}_{c}"]) for c in CONTROLS}
                for b in m3.BITS}
    return dict(n=len(records), machines=machines, vs_teacher=vs_teacher, construct_vs=controls)


def main():
    if version("popgym") != "1.0.7":
        raise RuntimeError("Expected POPGym 1.0.7")
    policies, hashes = tables()
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("archive hash mismatch")
    with ZipFile(ARCHIVE) as archive:
        rows = replay(archive, policies)
    unique = [r for r in rows if r[0] == r[1]]
    full = summarize(rows)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "count.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_id", "first_id"] + [f"{name}_{field}" for name in rows[0][2]
                                                   for field in ("correct", "first_error")])
        for i, first, scores in rows:
            writer.writerow([i, first] + [v for score in scores.values() for v in score])
    summary = dict(env="CountRecallEasy", popgym=version("popgym"), numpy=np.__version__,
                   archive_sha256=SHA256, frozen_sha256=hashes,
                   csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), steps=STEPS,
                   first_error="1-based, 0 for perfect", primary="b7_construct minus teacher",
                   bootstrap=native.BOOT, bootstrap_seed=native.BOOT_SEED,
                   ci95="paired return percentile bootstrap by whole stream, grouped by delta",
                   duplicates=N - len(unique), unique_rule="lowest file_id per exact value/query stream",
                   all=full, unique=full if len(rows) == len(unique) else summarize(unique))
    (RESULTS / "count.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(f"{N} episodes, {len(unique)} unique, {full['machines']['teacher']['mean_return']=}")
    for name, pair in full["vs_teacher"].items():
        print(name, full["machines"][name]["mean_return"], pair)


if __name__ == "__main__":
    main()
