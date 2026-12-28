"""Compile, replay, and independently check both handoff studies."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

from . import game, expert, native, reference
from .compiler import solve
from .core import Oracle, indices
from .deploy import emit, rollout
from .pack import assignment, census, graph, limited

OUTPUT = Path(__file__).with_name("results")
LIMITS = (1, 2, 4, 8, 16, 32, 64)


def evaluate(program, seeds, protected):
    episodes = [rollout(program, s) for s in game.SAFE]
    checked = native.verify(seeds, episodes)
    wins = {i for i, (_, _, won) in enumerate(episodes) if won}
    writer, (roots, table) = program
    return dict(success=len(wins), fixed=len(wins - protected), lost=len(protected - wins),
                reward=round(sum(x[1] for x in episodes)/120, 9),
                steps=checked, writer_bytes=len(writer), worker_bytes=len(roots)+len(table),
                worker_sha256=sha256(roots+table).hexdigest(),
                success_mask=hex(sum(1 << w for w in wins))), episodes


def compare(episodes, teacher):
    """Bounds are over all per-trajectory layouts consistent with the first 14 rows."""
    result = {}
    for name, low in (("lower", True), ("upper", False)):
        total = wins = 0
        extreme = min if low else max
        for group in teacher["prefix_groups"]:
            n = group["episodes"]
            total += n * extreme(episodes[i][1] for i in group["boards"])
            wins += n * extreme(episodes[i][2] for i in group["boards"])
        result[name] = dict(success=wins, gain=round((total-teacher["native"]["return_sum"])/3000, 9))
    return result


def silent_ceiling(paths, depth, k):
    # Even a writer who sees the hidden layout must pick one of k fixed suffixes.
    freq = Counter(frozenset(game.SAFE[i]) - set(moves[:depth])
                   for i, (moves, h) in enumerate(paths) if len(h) >= depth)
    return sum(n for _, n in freq.most_common(k))


def analyze(label, planner, seeds, teacher, results, trials, witnesses):
    policy, paths = planner()
    full = [(moves, (len(h) - 8*(len(h) != 14))/14, len(h) == 14) for moves, h in paths]
    native.verify(seeds, full)
    protected = {i for i, (_, _, won) in enumerate(full) if won}
    base = dict(wins=len(protected), reward=round(sum(x[1] for x in full)/120, 9),
                teacher=compare(full, teacher), depths=[])
    for d in range(1, 14):
        t0 = perf_counter()
        rows, scripts, worlds, names, blocks = game.cut(paths, d)
        oracle = Oracle(rows, scripts)
        edges, _ = graph(oracle, blocks, "adaptive")
        count = census(oracle, blocks, edges, reference.feasible)
        log = dict(depth=d, histories=len(blocks), **count)
        key = dict(prefix=label, depth=d)
        small = tuple(tuple(rows[i] for i in indices(b)) for b in blocks[:7])
        minimum = reference.minimum(small)
        check, _, _ = solve(oracle, blocks[:7], "adaptive")
        assert minimum == len(check)
        log["small_min"] = minimum
        plan = {}
        for kind in ("next", "pairs", "fixed", "silent", "adaptive"):
            best, initial, stats = solve(oracle, blocks, kind)
            log[kind] = stats
            if best is None:
                continue
            plan[kind] = best
            stats["colors"] = assignment(blocks, best)
            assert stats["low"] <= stats["high"] <= stats["greedy"]
            if kind == "adaptive":
                plan["greedy"] = initial
                log["greedy_colors"] = assignment(blocks, initial)
                for group in best + initial:
                    assert reference.feasible(tuple(rows[t] for t in indices(group)))
            if kind == "pairs":
                assert all(not any(i in members and j in members
                                   for i in members for j in indices(edges[i]))
                           for members in ({i for i, b in enumerate(blocks) if b & g} for g in best))
                stats["invalid_bins"] = sum(bool(oracle.failure(group)) for group in best)
        timings = perf_counter() - t0
        base["depths"].append(log)
        row = dict(**key, histories=len(blocks), triples=count["compatible_triples"],
                   blocked=count["blocked_triples"])
        for kind in ("next", "pairs", "fixed", "silent", "adaptive"):
            row[kind] = log[kind].get("high", "-")
            row[kind+"_lower"] = log[kind].get("low", "-")
        row["greedy"] = log["adaptive"]["greedy"]
        results.append(row)
        print(label, d, row["adaptive"], row["fixed"], round(timings, 3), flush=True)
        for k in LIMITS:
            limit = silent_ceiling(paths, d, k)
            for method in ("fixed", "silent", "adaptive", "greedy"):
                kind = "adaptive" if method == "greedy" else method
                groups = plan.get(method)
                if groups and len(groups) <= k:
                    mapping = assignment(blocks, groups)
                else:
                    groups, mapping = limited(oracle, blocks, kind, k)
                assert 0 < len(groups) <= k
                for i, b in enumerate(blocks):
                    assert b & sum(groups) == b & groups[mapping[i]]
                program = emit(policy, d, dict(zip(names, mapping)),
                               [oracle.tree(g, kind) for g in groups])
                scores, episodes = evaluate(program, seeds, protected)
                selected = {worlds[i] for i in indices(sum(groups))}
                assert all(episodes[i][2] for i in selected)
                if kind == "fixed":
                    assert all(episodes[i][0] == paths[i][0] for i in selected)
                if kind == "silent":
                    assert scores["success"] <= limit
                if method == "adaptive" and len(selected) == len(protected):
                    log["protected_teacher"] = compare(episodes, teacher)
                    if label == "optimum":
                        assert scores["success"] == 102
                trials.append(dict(**key, k=k, policy=method, messages=len(groups),
                                   protected=len(selected), silent_upper=limit, **scores))
                if method == "adaptive" and k == 8 and d == 7:
                    # Store the public-history mapping separately from the executable tables.
                    witnesses[label] = dict(messages={"".join(map(str, h)): j
                                                      for h, j in zip(names, mapping)},
                                            writer=program[0].hex(), roots=program[1][0].hex(),
                                            worker=program[1][1].hex(), scores=scores)
        oracle.failure.cache_clear()
    return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    seeds = native.corpus()
    teacher = json.loads((OUTPUT / "teacher.json").read_text("utf8"))
    results, trials, witnesses = [], [], {}
    report = {"seeds": seeds}
    for label, planner in (("registered", game.baseline), ("optimum", expert.baseline)):
        report[label] = analyze(label, planner, seeds, teacher, results, trials, witnesses)
    for name, data in (("bounds", results), ("policies", trials)):
        with (out / (name+".csv")).open("w", encoding="utf8", newline="") as f:
            table = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
            table.writeheader()
            table.writerows(data)
    for name, data in (("proofs", report), ("machines", witnesses)):
        (out / (name+".json")).write_text(json.dumps(data, indent=2)+"\n", "utf8")


if __name__ == "__main__":
    main()
