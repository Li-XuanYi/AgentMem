"""Check reward-free execution of front and old on the paired boards."""
import csv
from collections import Counter
from hashlib import file_digest
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np

from ..frontier.policy import act
from .board import ARCHIVE, DEAL_SEED, N, RESULTS, SCALE, SHA256, complete, environment, start


def frame_act(mode, memory, frame):
    """On these policies' legal paths, paired ranks add even counts.

    A first flip adds one odd count. Two distinct flips add zero (match)
    or two (miss). This rule need not hold for arbitrary teacher actions.
    """
    if all(x == 13 for x in frame):
        signal = None
    else:
        counts = Counter(frame)
        odd = sum(n % 2 for rank, n in counts.items() if rank != 13)
        if odd > 2:
            raise ValueError("invalid phase on legal two-flip path")
        signal = (1, 0, -1)[odd]
    return act(mode, memory, frame, signal), signal


def check(env, ranks, mode, row, counts):
    obs = start(env, ranks)
    memory = reference_memory = reward = None
    ticks = 0
    for step in range(1, 105):
        frame = tuple(obs.tolist())
        # Only the auditor below can use the previous reward. Keep two
        # registers and drive the environment with the frame-only action.
        (action, memory, event), signal = frame_act(mode, memory, frame)
        ref, reference_memory, label = act(mode, reference_memory, frame, reward)
        counts["actions"] += 1
        counts["action_mismatches"] += int(action != ref)
        counts["memory_mismatches"] += int(memory != reference_memory)
        counts["label_mismatches"] += int(event != label)
        counts["invalid_phases"] += int(signal != (None if reward is None else np.sign(reward)))
        counts[{None: "reset", 0: "first", 1: "match", -1: "miss"}[signal]] += 1
        obs, reward, terminal, timeout, _ = env.step(action)
        ticks += round(SCALE * reward)
        if terminal or timeout:
            expected = tuple(int(row[f"{mode}_{key}"]) for key in ("ticks", "complete", "flips"))
            assert (ticks, int(terminal), step) == expected
            return
    raise AssertionError("missing episode boundary")


def main():
    with ARCHIVE.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected POPGym.zip")
    table = RESULTS / "board.csv"
    with table.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    assert digest == json.loads((RESULTS / "board.json").read_text(encoding="utf8"))["csv_sha256"]
    env, origin = environment()
    methods = {m: Counter() for m in ("front", "old")}
    with ZipFile(ARCHIVE) as archive, table.open(encoding="ascii") as f:
        for i, row in zip(range(N), csv.DictReader(f), strict=True):
            assert i == int(row["id"])
            name = f"POPGym/popgym-ConcentrationHard-v0/train_data_{i}.npz"
            with np.load(BytesIO(archive.read(name)), allow_pickle=False) as data:
                ranks, _, _ = complete(data["obs"][:, 0], data["action"], data["reward"], DEAL_SEED + i)
            for mode, counts in methods.items():
                check(env, ranks, mode, row, counts)
            if (i + 1) % 500 == 0:
                print(i + 1, "paired deals", flush=True)
    env.close()
    for counts in methods.values():
        assert counts["reset"] == N and counts["actions"] == 2 * counts["first"]
        assert all(counts[key] == 0 for key in ("action_mismatches", "memory_mismatches",
                                                "label_mismatches", "invalid_phases"))
    report = dict(origin=origin, archive_sha256=SHA256, csv_sha256=digest,
                  count=N, deal_seed_plus_id=DEAL_SEED, methods=methods,
                  actions=sum(c["actions"] for c in methods.values()))
    output = json.dumps(report, indent=2)
    (RESULTS / "frame.json").write_bytes((output + "\n").encode("utf8"))
    print(output)


if __name__ == "__main__":
    main()
