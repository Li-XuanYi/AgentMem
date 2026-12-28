"""Paired deferral replication and one-decision intervention in POPGym."""
from collections import Counter
import json

from . import flex, policy
from .native import RESULTS, WIDTHS, environment, inference, paired, summarize

SEEDS = range(741000, 742024)


def rollout(env, seed, mode, width, change_first=False):
    obs, _ = env.reset(seed=seed)
    memory = reward = reference = None
    events = Counter()
    score = 0.0
    path = []
    first_change = None
    collected = set()
    for _ in range(104):
        board = tuple(obs.tolist())
        action, memory, tag = flex.act(mode, width, memory, board, reward,
                                       intervene=change_first and first_change is None)
        assert len(memory) == width and action not in collected
        if mode == "immediate":
            old, reference, _ = policy.act("implicit", width, reference, board, reward)
            assert (old, reference) == (action, memory)
        if first_change is None and tag in ("deferred", "forced_once"):
            first_change = len(path)
        if len(path) % 2:
            assert action != path[-1]
        events[tag] += 1
        path.append(action)
        obs, reward, terminal, timeout, _ = env.step(action)
        assert (len(path) % 2 == 1) == (reward == 0)
        if tag in ("cash", "cash_old", "known"):
            assert reward > 0
        if reward > 0:
            collected.update(path[-2:])
        score += reward
        if terminal or timeout:
            break
    assert terminal or timeout
    ticks = round(score*52)
    miss = (len(path)-len(collected))//2
    assert abs(score*52-ticks) < 1e-8 and ticks == len(collected)-miss
    assert terminal == (len(collected) == 52)
    row = dict(ticks=ticks, complete=int(terminal), flips=len(path),
               revisits=len(path)-len(set(path)), stuck=52-len(set(path)),
               commitments=events["new_pair"]+events["exit"]+events["forced_once"]+events["finish_pair"],
               held=0, misses=miss, exits=events["exit"], delayed=events["deferred"],
               final_pair=events["finish_pair"], timeout=int(timeout),
               unfinished=int(timeout and not terminal), first_change=first_change)
    return row, path


def means(rows):
    result = summarize(rows)
    for key in ("misses", "exits", "delayed", "final_pair", "timeout", "unfinished"):
        result[key] = sum(v[key] for v in rows)/len(rows)
    result["deals_with_exit"] = sum(bool(v["exits"]) for v in rows)
    result["deals_with_deferral"] = sum(bool(v["delayed"]) for v in rows)
    return result


def study():
    env, origin = environment()
    report = dict(origin=origin, first_seed=SEEDS.start, count=len(SEEDS), budgets={},
                  episodes=0, steps=0, extra_episodes=0, extra_steps=0, repeated_prefix_steps=0)
    for width in WIDTHS:
        samples = {m:[] for m in flex.MODES}
        treated, opposite, counter = [], [], []
        m = flex.limit(width)
        for seed in SEEDS:
            for mode in flex.MODES:
                row, path = rollout(env, seed, mode, width)
                report["episodes"] += 1
                report["steps"] += row["flips"]
                samples[mode].append(row)
                if mode == "immediate" and width == 5:
                    assert path == extra_path
                if mode == "extra":
                    extra_path = path
                if mode != "defer":
                    continue
                t = row["first_change"]
                if t is None:
                    counter.append(row)
                    continue
                changed, altered = rollout(env, seed, mode, width, change_first=True)
                assert changed["first_change"] == t
                assert path[:t] == altered[:t] and path[t] != altered[t]
                report["extra_episodes"] += 1
                report["extra_steps"] += changed["flips"]
                report["repeated_prefix_steps"] += t
                counter.append(changed)
                treated.append(row)
                opposite.append(changed)
        base = samples["defer"]
        stats = dict(limit=m, d13=flex.space(width, 13, m)._asdict(),
                     means={k:means(v) for k, v in samples.items()},
                     defer_minus={k:paired(52, base, v) for k, v in samples.items()},
                     first=dict(triggered=len(treated), all=paired(52, base, counter),
                                conditional=paired(52, treated, opposite) if treated else None,
                                average_extra_steps=sum(v["flips"] for v in opposite)/len(SEEDS)))
        if width == 5:
            report["primary_defer_minus_immediate"] = inference(
                [a["ticks"]-b["ticks"] for a, b in zip(base, samples["immediate"], strict=True)], 52)
        report["budgets"][width] = stats
        print(width, stats["defer_minus"], flush=True)
    env.close()
    return report


if __name__ == "__main__":
    data = study()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"flex.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    print(data["primary_defer_minus_immediate"])
