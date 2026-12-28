"""Check fixed, post-hoc counterexamples on complete public-history blocks.

World IDs are zero-based indices in game.BOARDS. Discovery is exploratory.
The times below cover certificate generation and checking, outside the search
comparison. The independent lower bound does not call a SAT solver.
"""
import argparse
import json
from functools import cache
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

from experiments.obligations import expert, game, reference
from experiments.obligations.core import indices
from .audit import score
from .sat import solve


CASES = {
    "expert": dict(
        four=[117, 119, 112, 107],
        ties=[[119, 93], [97, 68]],
        projection=[119, 116, 118, 115, 117, 106, 98, 97, 103, 100, 93, 99, 73, 68],
        clique=[118, 117, 115, 103, 111, 99],
    ),
    "game": dict(
        four=[118, 119, 116, 104],
        ties=[[98, 20], [78, 96], [98, 60]],
        projection=[116, 104, 106, 103, 114, 64, 86, 78, 113, 99, 60,
                    98, 96, 20, 24, 41, 92, 85, 100, 22, 23, 93],
        clique=[103, 116, 98, 100, 93, 78],
    ),
}
CLIQUE12 = [52, 109, 111, 117, 118]


def merge(blocks, ties):
    """blocks maps a representative world ID to its entire public-history mask."""
    groups = list(blocks.values())
    assert len(set(groups)) == len(groups)
    for a, b in ties:
        i, j = (next(k for k, m in enumerate(groups) if m & blocks[x]) for x in (a, b))
        if i != j:
            groups[i] |= groups[j]
            groups.pop(j)
    return tuple(groups)


def enumerate_partitions(rows, groups, first, second):
    """Count legal first-layer partitions, first clicks and fitting choices.

    For three clicks the final alphabet must fit in the final layer. A second
    code then specifies (click, final click for each of the three clues). A
    repeat cannot win, so a final click equal to the second is never needed.
    For two clicks each second code just specifies a click. A branch of the
    first code must choose a single rule compatible with all rows on it.
    """
    start = perf_counter()
    active = tuple(indices(sum(groups)))
    labels = sorted(set().union(*(rows[i] for i in active)))
    depth = len(rows[active[0]])
    assert depth in (2, 3) and all(len(rows[i]) == depth for i in active)
    rules = [(b, out) for b in labels
             for out in product([c for c in labels if c != b], repeat=3 if depth == 3 else 0)]
    viable = {}
    for i in active:
        row = rows[i]
        for a in row:
            rest = row.keys() - {a}
            viable[a, i] = sum(1 << j for j, (b, out) in enumerate(rules)
                               if b in rest and (not out or out[row[b]] in rest))

    @cache
    def options(mask):
        # One entry per possible first click, even when two choices are constant.
        choices = []
        for a in labels:
            branches = {}
            for i in indices(mask):
                if a not in rows[i]:
                    break
                r = rows[i][a]
                branches[r] = branches.get(r, -1) & viable[a, i]
                if not branches[r]:
                    break
            else:
                choices.append(tuple(branches.values()))
        return choices

    @cache
    def fits(needs, budget):
        if not needs:
            return True
        if not budget:
            return False
        # A hitting set must contain one of these rules. A chosen rule can
        # simultaneously serve every other branch accepting that same rule.
        for j in indices(min(needs, key=int.bit_count)):
            if fits(tuple(m for m in needs if not (m >> j & 1)), budget - 1):
                return True
        return False

    counts = dict(partitions=0, first_choices=0, fitting_choices=0)

    def visit(todo, classes):
        if not todo:
            counts["partitions"] += 1
            for actions in product(*(options(g) for g in classes)):
                needs = tuple(sorted({m for action in actions for m in action}))
                counts["first_choices"] += 1
                counts["fitting_choices"] += int(fits(needs, second))
            return
        # A deterministic next atom and one fresh class remove code renamings.
        possible = {b: [i for i, g in enumerate(classes) if options(b | g)] for b in todo}
        b = min(todo, key=lambda x: (len(possible[x]), sum(bool(options(x | y)) for y in todo)))
        rest = tuple(x for x in todo if x != b)
        for i in possible[b]:
            visit(rest, classes[:i] + (classes[i] | b,) + classes[i + 1:])
        if len(classes) < first and options(b):
            visit(rest, classes + (b,))

    visit(groups, ())
    counts.update(first=first, second=second, candidate_rules=len(rules),
                  seconds=round(perf_counter() - start, 4))
    return counts


def four_rows(rows, worlds, by_world, ids):
    """The U,V,W,Z subpopulation; no other original wins are claimed here."""
    blocks = {i: by_world[i] for i in ids}
    assert all(b.bit_count() == 1 for b in blocks.values())
    u, v, w, z = ids
    ties = [[u, v], [w, z]]
    checks = []
    for equal, budget in [(ties, 2), (ties[:1], 2), (ties[1:], 2), (ties, 3)]:
        result = enumerate_partitions(rows, merge(blocks, equal), 2, budget)
        checks.append(dict(ties=equal, **result))
    assert checks[0]["first_choices"] and not checks[0]["fitting_choices"]
    assert all(r["fitting_choices"] for r in checks[1:])
    return dict(worlds=ids, rows=[rows[worlds.index(i)] for i in ids], checks=checks)


def certify(label, policy, paths, depth):
    case = CASES[label]
    rows, _, worlds, names, blocks = game.cut(paths, depth)
    by_world = {i: blocks[names.index(paths[i][1][:depth])] for i in worlds}
    clique = case["clique"] if depth == 11 else CLIQUE12
    for i, j in combinations(clique, 2):
        assert not reference.feasible(tuple(rows[q] for q in indices(by_world[i] | by_world[j])))
    k = len(clique)
    out = dict(wins=len(worlds), histories=len(blocks), first_lower_clique=clique)

    def check(ties, width, expected):
        equal = [(blocks.index(by_world[i]), blocks.index(by_world[j])) for i, j in ties]
        trial = solve(rows, blocks, width, ties=equal, first=k if width > k else None)
        if trial["status"] != expected:
            raise RuntimeError((label, depth, ties, width, trial["status"], expected))
        trial.update(world_ties=ties, history_ties=equal, first=k, width=width)
        if expected == "sat":
            program = trial["program"]
            assert max(program["codes"]) < k
            assert all(program["codes"][i] == program["codes"][j] for i, j in equal)
            # Canonicalize the last layer: one address per possible last click.
            # score() uses rectangular tables, so keep unused padding in the file.
            prev, last = program["layers"][-2:]
            labels = sorted({row[0] for row in last})
            for row in prev:
                row[1:] = [labels.index(last[c][0]) for c in row[1:]]
            last[:len(labels)] = [[a, 0, 0, 0] for a in labels]
            trial["last_labels"] = labels
            result = score(label, policy, paths, "witness", depth, program, width)
            assert result["lost"] == result["rescued"] == 0
            trial["native"] = result
        return trial

    if depth == 12:
        out["four_only"] = four_rows(rows, worlds, by_world, case["four"])
        out["full"] = check([], k, "sat")
        return out
    ties = case["ties"]
    subset = {i: by_world[i] for i in case["projection"]}
    out["projection"] = [[worlds[j] for j in indices(m)] for m in subset.values()]
    result = enumerate_partitions(rows, merge(subset, ties), k, k)
    assert result["first_choices"] and not result["fitting_choices"]
    out["independent"] = result
    out["joint"] = check(ties, k, "unsat")
    out["delete_one"] = [check(ties[:i] + ties[i + 1:], k, "sat") for i in range(len(ties))]
    out["extra_middle"] = check(ties, k + 1, "sat")
    return out


def run():
    start = perf_counter()
    out = {}
    for label, planner in (("expert", expert), ("game", game)):
        policy, paths = planner.baseline()
        out[label] = {str(d): certify(label, policy, paths, d) for d in (12, 11)}
    out["recheck_seconds"] = round(perf_counter() - start, 4)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    data = run()
    (folder / "witness.json").write_text(json.dumps(data) + "\n", encoding="utf8")
    print("Rechecked both prefixes in", data["recheck_seconds"], "seconds")
