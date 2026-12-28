"""Check all integer bounds without PySAT, including the non-clique cases."""
from itertools import combinations
import json
from pathlib import Path

from . import expert, game
from .core import Oracle
from .audit import inspect_three


def colorable(compatible, n, k, anchors):
    """Independent exhaustive search. The clique may be precolored by symmetry."""
    nodes = 0

    def search(bins, rest):
        nonlocal nodes
        nodes += 1
        if not rest:
            return True
        choices = None
        for i in rest:
            legal = [j for j, group in enumerate(bins) if compatible(group + (i,))]
            if not legal:
                return False
            if choices is None or len(legal) < len(choices):
                target, choices = i, legal
        for j in choices:
            child = bins[:j] + (bins[j] + (target,),) + bins[j+1:]
            if search(child, rest - {target}):
                return True
            if not bins[j]:
                break
        return False

    init = tuple((i,) for i in anchors) + ((),) * (k - len(anchors))
    feasible = search(init, set(range(n)) - set(anchors))
    return feasible, nodes


def check(label, d, paths, stats):
    rows, scripts, _, _, blocks = game.cut(paths, d)
    oracle = Oracle(rows, scripts)
    legal = [set(a for a in oracle.keys if not b & ~oracle.domains[a]) for b in blocks]
    edges = {(i, j) for i, j in combinations(range(len(blocks)), 2)
             if not oracle.possible(blocks[i] | blocks[j])}

    def pairs(group):
        return not any((min(i, j), max(i, j)) in edges for i, j in combinations(group, 2))

    def common(group):
        return not group or bool(set.intersection(*(legal[i] for i in group)))

    for kind in ("fixed", "silent", "pairs", "next", "adaptive"):
        s = stats[kind]
        if s.get("impossible"):
            assert kind == "silent" and any(not oracle.possible(b, kind) for b in blocks)
            continue
        k, anchors = s["high"], s["clique"]
        assert k == s["low"] and 1 <= len(anchors) <= k
        assert len(s["colors"]) == len(blocks) and set(s["colors"]) == set(range(k))
        for j in range(k):
            group = [i for i, c in enumerate(s["colors"]) if c == j]
            if kind == "pairs":
                assert pairs(group)
            else:
                assert oracle.possible(sum(blocks[i] for i in group), kind)
        relation = "adaptive" if kind == "pairs" else kind
        assert all(0 <= i < len(blocks) for i in anchors)
        assert all(not oracle.possible(blocks[i] | blocks[j], relation)
                   for i, j in combinations(anchors, 2))
        if len(anchors) == k:
            continue
        if kind == "next":
            # Assigning one first action to each message is a hitting set.
            assert not any(all(cover.intersection(choices) for choices in legal)
                           for cells in combinations(oracle.keys, k-1) for cover in [set(cells)])
        elif kind in ("adaptive", "pairs"):
            if kind == "adaptive" and (label, d) == ("optimum", 3):
                assert k == 4 and inspect_three()[2] == 0
                continue
            # Pair and next-action conditions alone sometimes rule out k-1.
            feasible = pairs if kind == "pairs" else lambda g: pairs(g) and common(g)
            possible, nodes = colorable(feasible, len(blocks), k-1, anchors)
            print(label, d, kind, nodes, flush=True)
            assert not possible
        else:
            raise AssertionError((kind, label, d))


def audit():
    data = json.loads((Path(__file__).parent / "results/proofs.json").read_text("utf8"))
    for label, planner in (("registered", game.baseline), ("optimum", expert.baseline)):
        paths = planner()[1]
        depths = data[label]["depths"]
        assert len(depths) == 13
        for d, stats in enumerate(depths, 1):
            assert stats["depth"] == d
            check(label, d, paths, stats)
    print("Verified 26 cuts x 5 criteria")


if __name__ == "__main__":
    audit()
