"""Post hoc pathwise credit audit. Never feeds scores to the agent."""
from collections import Counter
import json

from .flex import act
from .flex_run import SEEDS
from .native import RESULTS, environment


def differences(sequence):
    """Marginal eager failure count at each prefix, and its resolution lag."""
    parity = set()
    starts = []
    for i, name in enumerate(sequence):
        parity.symmetric_difference_update([name])
        starts.append(name in parity and i+1 < len(sequence) and sequence[i+1] != name)
    if parity:
        raise ValueError("all multiplicities must be even")
    values, lag = [0]*len(sequence), [0]*len(sequence)
    for i in range(len(sequence)-2, -1, -1):
        if starts[i]:
            values[i] = 1-values[i+1]
            lag[i] = 1+lag[i+1]
    return values, lag


def eager_failures(sequence):
    """Ordinary immediate matching, solely for checking the identity."""
    pending = set()
    failed = i = 0
    while i < len(sequence):
        x = sequence[i]
        i += 1
        if x in pending:
            pending.remove(x)
        else:
            y = sequence[i]
            i += 1
            if y != x:
                failed += 1
                pending.symmetric_difference_update((x, y))
    assert not pending
    return failed


def stream_total(events):
    """Read (rank, uses_old_mate) once, with no lookahead or replay.

    At each boundary (lo, hi) gives the sum over the processed prefix
    for two possible values of the next difference. The most recent
    event is held out until its successor is known.
    """
    parity = lo = hi = 0
    previous = None
    for name, single in events:
        if previous is not None:
            x, used = previous
            if parity & (1 << x) and name != x:
                lo, hi = hi+int(used), lo
            else:
                hi = lo
        parity ^= 1 << name
        previous = name, single
    if parity:
        raise ValueError("unpaired name")
    return lo


def trace(env, seed, mode, force=False):
    obs, _ = env.reset(seed=seed)
    memory = reward = None
    path, sequence, singles = [], [], set()
    events = Counter()
    known = set()
    changed = failures = 0
    suffix = None
    first = None
    for step in range(104):
        action, memory, tag = act(mode, 5, memory, tuple(obs.tolist()), reward,
                                  intervene=force and not changed)
        if tag == "forced_once":
            changed += 1
        if suffix is None and tag in ("deferred", "forced_once"):
            suffix = step
        path.append(action)
        events[tag] += 1
        obs, reward, terminal, timeout, _ = env.step(action)
        fresh = action not in known
        if fresh:
            assert action == len(known)
            sequence.append(int(obs[action]))
            known.add(action)
        if step % 2:
            if first and not fresh:
                assert reward > 0
                singles.add(len(sequence)-1)
            elif not first:
                assert not fresh and reward > 0
            failures += int(reward < 0)
        else:
            first = fresh
        if terminal or timeout:
            break
    assert terminal and len(known) == 52 and failures <= 26
    values, lag = differences(sequence)
    credited = {i for i in singles if values[i]}
    total = stream_total((name, i in singles) for i, name in enumerate(sequence))
    assert len(credited) == total == eager_failures(sequence)-failures
    seen = Counter()
    for i, name in enumerate(sequence):
        seen[name] += 1
        if i in credited:
            assert seen[name] == 3
    return dict(sequence=sequence, path=path, failures=failures, credited=credited,
                lag=lag, single=singles, first=suffix)


def audit():
    env, _ = environment()
    totals = Counter()
    lags = Counter()
    categories = Counter()
    for seed in SEEDS:
        base = trace(env, seed, "immediate")
        actual = trace(env, seed, "defer")
        other = trace(env, seed, "always")
        totals["episodes"] += 3
        totals["flips"] += sum(len(r["path"]) for r in (base, actual, other))
        assert not base["credited"]
        assert actual["sequence"] == base["sequence"] == other["sequence"]
        for name, row in (("defer", actual), ("always", other)):
            totals[name+"_failures"] += row["failures"]
            totals[name+"_gains"] += len(row["credited"])
        totals["eager_failures"] += base["failures"]
        lags.update(actual["lag"][i] for i in actual["credited"])
        at = actual["first"]
        if at is None:
            continue
        forced = trace(env, seed, "defer", force=True)
        assert forced["sequence"] == base["sequence"]
        assert forced["first"] == at and forced["path"][:at] == actual["path"][:at]
        totals["episodes"] += 1
        totals["flips"] += len(forced["path"])
        gain = actual["credited"]-forced["credited"]
        loss = forced["credited"]-actual["credited"]
        assert len(gain)-len(loss) == forced["failures"]-actual["failures"]
        categories[f"{len(gain)} gained / {len(loss)} lost"] += 1
        totals["first_added"] += len(gain)
        totals["first_displaced"] += len(loss)
        totals["first_positive"] += int(len(gain) > len(loss))
        totals["first_negative"] += int(len(gain) < len(loss))
    env.close()
    frozen = json.loads((RESULTS/"flex.json").read_text(encoding="utf8"))["budgets"]["5"]
    for name, key in (("defer", "defer"), ("eager", "immediate"), ("always", "always")):
        assert totals[name+"_failures"] == frozen["means"][key]["misses"]*len(SEEDS)
    assert totals["first_positive"] == frozen["first"]["all"]["up"]
    assert totals["first_negative"] == frozen["first"]["all"]["down"]
    return dict(totals=dict(totals), credit_changes=dict(sorted(categories.items())),
                ones_before_zero=dict(sorted(lags.items())))


if __name__ == "__main__":
    data = audit()
    (RESULTS/"credit.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    print(data)
