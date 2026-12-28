"""Audit the public PPO-GRU demonstrations with python -m experiments.obligations.teacher."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.obligations.game import BOARDS, SAFE
from experiments.obligations.native import corpus

SHA256 = "29a763f4441e69388ff8022d3f3600c58270efe93bafbc462354cb2cb1cbb8de"
PREFIX = "POPGym/popgym-MineSweeperEasy-v0/"
OUTPUT = Path(__file__).with_name("results") / "teacher.json"
N, LIMIT = 3000, 14
SCALE, NEW, REPEAT, MINE = 168, 12, -7, -96


def load(archive, name):
    """Validate the recorded done flag separately from the 1.0.7 time limit."""
    import numpy as np

    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
        obs, actions, rewards, done = (data[k] for k in ("obs", "action", "reward", "done"))
    n = len(rewards)
    if (not 1 <= n <= LIMIT + 1 or obs.shape != (n, 1) or actions.shape != (n, 2)
            or rewards.shape != (n,) or any(a.dtype.kind not in "iu" for a in (obs, actions))
            or obs.min() < 0 or obs.max() > 2 or actions.min() < 0 or actions.max() > 3
            or not np.array_equal(done, np.arange(n) == n - 1)):
        raise ValueError(f"invalid trajectory in {name}")
    ticks = {k / SCALE: k for k in (NEW, REPEAT, MINE)}
    return tuple((int(o[0]), 4 * int(a[0]) + int(a[1]), ticks[r])
                 for o, a, r in zip(obs, actions, rewards, strict=True))


def compatible(trace):
    """Filter all layouts using pre-action clues and rewards. No final clue is recorded."""
    worlds = list(range(len(BOARDS)))
    seen = set()
    clue_source = None
    for step, (obs, action, ticks) in enumerate(trace, 1):
        if (action in seen) != (ticks == REPEAT):
            raise ValueError("inconsistent repeat reward")
        worlds = [i for i in worlds
                  if (0 if clue_source is None else SAFE[i][clue_source]) == obs
                  and (action in BOARDS[i]) == (ticks == MINE)]
        if not worlds:
            raise ValueError("no compatible layout")
        if ticks == NEW:
            seen.add(action)
        if (ticks == MINE or len(seen) == LIMIT) and step < len(trace):
            raise ValueError("action after termination")
        clue_source = action
    if len(trace) < LIMIT and trace[-1][2] != MINE:
        raise ValueError("premature stop")
    return tuple(worlds)


def check_native(env, seed, trace):
    """Replay until the first termination or truncation, never stepping past it."""
    clue, _ = env.reset(seed=seed)
    opened = set()
    for step, (obs, action, ticks) in enumerate(trace[:LIMIT], 1):
        if clue != obs:
            raise AssertionError("native clue mismatch")
        clue, reward, done, trunc, _ = env.step(divmod(action, 4))
        if ticks == NEW:
            opened.add(action)
        terminal = ticks == MINE or len(opened) == LIMIT
        if (reward != ticks / SCALE or done != terminal
                or trunc != (step == LIMIT and not terminal)):
            raise AssertionError("native reward or stopping mismatch")
    if not (done or trunc):
        raise AssertionError("incomplete native trajectory")
    if len(trace) > LIMIT and (not trunc or clue != trace[LIMIT][0]):
        raise AssertionError("invalid observation at truncation")


def summarize(traces, groups):
    returns, lengths, safe, sizes = (Counter() for _ in range(4))
    repeats = 0
    for trace, n in traces.items():
        returns[sum(t for _, _, t in trace)] += n
        lengths[len(trace)] += n
        safe[sum(t == NEW for _, _, t in trace)] += n
        repeats += n * sum(t == REPEAT for _, _, t in trace)
    for group in groups:
        sizes[len(group["boards"])] += group["episodes"]
    count = sum(traces.values())
    total = sum(k * v for k, v in returns.items())
    return dict(episodes=count, unique_traces=len(traces), duplicates=count - len(traces),
                steps=sum(k * v for k, v in lengths.items()), repeated_clicks=repeats,
                return_sum=total / SCALE, mean_return=total / (SCALE * count),
                successes=safe[LIMIT], completion_rate=safe[LIMIT] / count,
                identified=sizes[1], identified_rate=sizes[1] / count,
                compatible_layouts_histogram=dict(sorted(sizes.items())),
                return_ticks_histogram=dict(sorted(returns.items())),
                steps_histogram=dict(sorted(lengths.items())),
                opened_safe_histogram=dict(sorted(safe.items())))


def group_rows(grouped):
    """The same denominators apply to both scoring horizons."""
    rows = []
    for boards, traces in sorted(grouped.items()):
        row = dict(boards=boards, episodes=sum(traces.values()))
        for label, limit in (("", LIMIT), ("archive_", LIMIT + 1)):
            ticks = successes = 0
            for trace, n in traces.items():
                ticks += n * sum(t for _, _, t in trace[:limit])
                successes += n * (sum(t == NEW for _, _, t in trace[:limit]) == LIMIT)
            row[label + "return_sum"] = ticks / SCALE
            row[label + "successes"] = successes
        rows.append(row)
    return rows


def audit(path):
    from popgym.envs.minesweeper import MineSweeperEasy

    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != SHA256:
            raise ValueError("archive checksum mismatch")
    names = [f"{PREFIX}train_data_{i}.npz" for i in range(N)]
    with ZipFile(path) as archive:
        if sorted(n for n in archive.namelist() if n.startswith(PREFIX) and n != PREFIX) != sorted(names):
            raise ValueError("unexpected archive members")
        traces = Counter(load(archive, name) for name in names)

    seeds = corpus()
    env = MineSweeperEasy()
    full, prefix = defaultdict(Counter), defaultdict(Counter)
    native = Counter()
    try:
        for trace, n in traces.items():
            boards = compatible(trace[:LIMIT])
            extended = compatible(trace)
            for i in boards:
                check_native(env, seeds[i], trace if i in extended else trace[:LIMIT])
            native[trace[:LIMIT]] += n
            prefix[boards][trace] += n
            full[extended][trace] += n
    finally:
        env.close()
    groups, prefix_groups = group_rows(full), group_rows(prefix)
    return dict(env="MineSweeperEasy", popgym=version("popgym"), numpy=version("numpy"),
                archive_sha256=SHA256, source="RATE PPO-GRU train_data_0..2999",
                units="Undiscounted reward per episode. One tick = 1/168. Histograms count episodes.",
                reward_ticks=dict(new=NEW, repeat=REPEAT, mine=MINE),
                success="All 14 distinct safe squares opened. Rates are fractions of episodes.",
                duplicates="Copies after first exact pre-action clues, actions and rewards. Done checked.",
                horizons="Native stops at 14 or earlier termination. Archive includes recorded row 15.",
                check="Native replay through step 14. Only the layout and reward rules check action 15.",
                late_stops=sum(n for trace, n in traces.items() if len(trace) > LIMIT),
                layout_ids="Zero-based combinations(range(16), 2), square = 4*row + column.",
                grouping="All rows for groups, at most 14 for prefix_groups. Unprefixed scores are native.",
                native=summarize(native, prefix_groups), archive=summarize(traces, groups),
                groups=groups, prefix_groups=prefix_groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".aris/s50/POPGym.zip"))
    report = audit(parser.parse_args().archive)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Keep each layout group on one line for inspection and small diffs.
    fields = []
    for key, value in report.items():
        if key in ("groups", "prefix_groups"):
            encoded = "[\n    " + ",\n    ".join(map(json.dumps, value)) + "\n  ]"
        else:
            encoded = json.dumps(value, indent=2).replace("\n", "\n  ")
        fields.append(f'  "{key}": {encoded}')
    OUTPUT.write_text("{\n" + ",\n".join(fields) + "\n}\n", encoding="utf-8", newline="\n")
    for key in ("native", "archive"):
        print(key, {k: report[key][k] for k in ("episodes", "mean_return", "successes", "identified")})


if __name__ == "__main__":
    main()
