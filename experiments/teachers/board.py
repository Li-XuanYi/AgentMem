"""ConcentrationHard on one conditional rank completion per demonstration."""
import csv
from collections import Counter
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..commitment.native import environment
from ..frontier.policy import act


ARCHIVE = Path(".aris/s50/POPGym.zip")
SHA256 = "29a763f4441e69388ff8022d3f3600c58270efe93bafbc462354cb2cb1cbb8de"
RESULTS = Path(__file__).parent / "results"
METHODS = ("teacher", "front", "old", "random")
N, SCALE = 3000, 104
DEAL_SEED, RANDOM_SEED, BOOT_SEED = 50600000, 50610000, 50620000


def complete(obs, actions, rewards, seed):
    """Draw uniformly without replacement from ranks consistent with the log."""
    rng = np.random.default_rng(seed)
    ranks = obs.min(axis=0)
    hidden = ranks == 13
    unknown = int(hidden.sum())
    remaining = np.repeat(np.arange(13), 4 - np.bincount(ranks[~hidden], minlength=13))
    constraint = "none"
    # Only the last action lacks a subsequent frame. A new position cannot
    # already be face up. Nonzero reward then tests it against the open card.
    last = actions[-1]
    if hidden[last] and rewards[-1] != 0:
        assert len(actions) >= 2 and rewards[-2] == 0
        previous = ranks[actions[-2]]
        assert previous < 13
        match = rewards[-1] > 0
        constraint = "equal" if match else "unequal"
        # Choose a copy, not a distinct rank. This weights possible ranks by
        # their residual multiplicities before permuting the other copies.
        index = rng.choice(np.flatnonzero((remaining == previous) == match))
        ranks[last] = remaining[index]
        remaining = np.delete(remaining, index)
    ranks[ranks == 13] = rng.permutation(remaining)
    assert np.all(np.bincount(ranks, minlength=13) == 4)
    return ranks, unknown, constraint


def start(env, ranks):
    """Install a permutation of physical cards. Suits never affect this task."""
    env.reset(seed=0)
    env.deck.idx[np.argsort(ranks, kind="stable")] = np.argsort(env.deck_idx_type, kind="stable")
    env.state = env.deck_idx_type[env.deck.idx].astype(np.int64)
    assert np.array_equal(env.state, ranks)
    env.obs = env.get_obs()
    return env.obs


def replay(env, ranks, obs, actions, rewards, done):
    frame = start(env, ranks)
    ticks = 0
    for t, action in enumerate(actions):
        assert np.array_equal(frame, obs[t]), ("observation", t)
        frame, reward, terminal, timeout, _ = env.step(int(action))
        assert reward == rewards[t], ("reward", t)
        assert done[t] == (terminal or timeout) == (t == len(actions) - 1), ("done", t)
        ticks += round(SCALE * reward)
    assert ticks == round(SCALE * rewards.sum())
    return ticks, int(terminal), len(actions)


def play(env, ranks, mode, i):
    frame = start(env, ranks)
    memory = reward = None
    ticks = 0
    if mode == "random":
        random_actions = np.random.default_rng(RANDOM_SEED + i).integers(52, size=104)
    for t in range(104):
        if mode == "random":
            action = int(random_actions[t])
        else:
            action, memory, _ = act(mode, memory, tuple(frame.tolist()), reward)
            assert len(memory) == 3
        frame, reward, terminal, timeout, _ = env.step(action)
        ticks += round(SCALE * reward)
        if terminal or timeout:
            return ticks, int(terminal), t + 1
    raise AssertionError("missing episode boundary")


def evaluate(archive, env, i):
    name = f"POPGym/popgym-ConcentrationHard-v0/train_data_{i}.npz"
    with np.load(BytesIO(archive.read(name)), allow_pickle=False) as data:
        obs, actions, rewards, done = (data[k] for k in ("obs", "action", "reward", "done"))
    n = len(actions)
    assert 0 < n <= 104 and obs.shape == (n, 1, 52)
    assert actions.shape == rewards.shape == done.shape == (n,)
    assert actions.dtype.kind in "iu" and 0 <= actions.min() <= actions.max() < 52
    obs = obs[:, 0]
    ranks, unknown, constraint = complete(obs, actions, rewards, DEAL_SEED + i)
    row = dict(id=i, unknown=unknown, final_constraint=constraint)
    for mode in METHODS:
        if mode == "teacher":
            scores = replay(env, ranks, obs, actions, rewards, done)
        else:
            scores = play(env, ranks, mode, i)
        for key, value in zip(("ticks", "complete", "flips"), scores, strict=True):
            row[f"{mode}_{key}"] = value
    return row


def paired(delta, scale):
    rng = np.random.default_rng(BOOT_SEED)
    means = np.concatenate([rng.choice(delta, size=(250, len(delta))).mean(axis=1)
                            for _ in range(40)]) / scale
    return dict(mean=float(delta.mean() / scale),
                interval=np.quantile(means, [.025, .975]).tolist(),
                positive=int((delta > 0).sum()), tied=int((delta == 0).sum()),
                negative=int((delta < 0).sum()))


def summarize(rows):
    scores = {m: np.array([[r[f"{m}_{k}"] for k in ("ticks", "complete", "flips")]
                           for r in rows], dtype=np.int64).T for m in METHODS}
    methods, comparisons = {}, {}
    for m, (ticks, complete, flips) in scores.items():
        methods[m] = {"return": float(ticks.mean() / SCALE), "complete": float(complete.mean()),
                      "successes": int(complete.sum()), "flips": float(flips.mean())}
        if m != "front":
            diff = paired(scores["front"][1] - complete, 1)
            comparisons[m] = {"return": paired(scores["front"][0] - ticks, SCALE),
                              "completion": diff, "repaired": diff["positive"], "harmed": diff["negative"]}
    return dict(methods=methods, comparisons=comparisons,
                replayed_steps=int(scores["teacher"][2].sum()),
                unknown_counts=dict(sorted(Counter(r["unknown"] for r in rows).items())),
                final_constraints=dict(Counter(r["final_constraint"] for r in rows)))


def main():
    with ARCHIVE.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected POPGym.zip")
    env, origin = environment()
    rows = []
    with ZipFile(ARCHIVE) as archive:
        for i in range(N):
            rows.append(evaluate(archive, env, i))
            if (i + 1) % 500 == 0:
                print(i + 1, "paired deals", flush=True)
    env.close()
    RESULTS.mkdir(exist_ok=True)
    table = RESULTS / "board.csv"
    with table.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with table.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    report = dict(origin=origin, archive_sha256=SHA256, csv_sha256=digest, count=N,
                  ticks_per_return_unit=SCALE, completion="terminated even if truncated",
                  conditional="One draw per file assuming uniform shuffle and nonprivileged teacher",
                  deal_seed_plus_id=DEAL_SEED, uniform_action_seed_plus_id=RANDOM_SEED,
                  intervals="front minus control, paired 95% percentile bootstrap, 10000 file resamples",
                  bootstrap_seed=BOOT_SEED, **summarize(rows))
    (RESULTS / "board.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("utf8"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
