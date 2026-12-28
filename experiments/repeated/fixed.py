"""Maximum exact replay with a new eight-way handoff after every action.

Run with --solve to discover witnesses (SciPy). The default audit replays
the tables, enumerates the small conflict witnesses and checks upper bounds
using only integer arithmetic and the Python standard library.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from functools import reduce
import json
from math import lcm
from operator import or_
from pathlib import Path
from time import perf_counter

from experiments.obligations import expert, game
from experiments.obligations.core import indices

K = 8
DEPTH = 7
STEPS = 14 - DEPTH
FILE = Path(__file__).with_name("results") / "fixed.json"
PLANNERS = {"optimum": expert.baseline, "registered": game.baseline}


def conflict(x, y, t):
    """A common code forces equal actions until the first distinct reply."""
    for (a, r), (b, s) in zip(x[t:], y[t:], strict=True):
        if a != b:
            return True
        if r != s:
            return False
    return False


class Replay:
    def __init__(self, paths):
        rows, scripts, self.worlds, _, _ = game.cut(paths, DEPTH)
        self.traces = [tuple((a, row[a]) for a in script)
                       for row, script in zip(rows, scripts, strict=True)]
        self.blocks = [game.cut(paths, DEPTH+t)[-1] for t in range(STEPS)]
        self.replies = [[sum(1 << i for i, x in enumerate(self.traces) if x[t][1] == r)
                         for r in range(3)] for t in range(STEPS)]
        self.bad = [[sum(1 << j for j, y in enumerate(self.traces) if conflict(x, y, t))
                     for x in self.traces] for t in range(STEPS)]
        self.visits = 0

    def mask(self, boards):
        assert len(set(boards)) == len(boards)
        return sum(1 << self.worlds.index(b) for b in boards)

    def partition(self, mask, start, stop):
        """Enumerate all partitions up to renaming codes, with a free suffix.

        Start with public-history blocks. At subsequent layers a block consists
        of everyone who shared the previous code and received the same reply.
        Pair compatibility suffices after the last bounded layer because the
        suffix can then branch freely on the observed reply string.
        """
        def visit(groups, t):
            if t == stop:
                return ()
            bad = self.bad[t]
            groups.sort(key=lambda g: -sum((bad[i] & mask).bit_count() for i in indices(g)))
            bans = [reduce(or_, (bad[i] for i in indices(g))) for g in groups]
            if any(ban & g for ban, g in zip(bans, groups)):
                return None

            def extend(j, bins):
                self.visits += 1
                if j == len(groups):
                    children = [b & r for b in bins for r in self.replies[t] if b & r]
                    rest = visit(children, t+1)
                    return None if rest is None else (bins,) + rest
                g = groups[j]
                for z, b in enumerate(bins):
                    if not bans[j] & b:
                        result = extend(j+1, bins[:z] + (b | g,) + bins[z+1:])
                        if result is not None:
                            return result
                if len(bins) < K:
                    return extend(j+1, bins + (g,))
                return None

            return extend(0, ())
        return visit([b & mask for b in self.blocks[start] if b & mask], start)

    def emit(self, parts):
        def code(block, bins):
            return next((z for z, b in enumerate(bins) if block & b), 0)

        layers = []
        for t, bins in enumerate(parts):
            layer = [[0]*4 for _ in range(K)]
            for z, b in enumerate(bins):
                layer[z][0] = self.traces[next(indices(b))][t][0]
                if t+1 < STEPS:
                    for r, reply in enumerate(self.replies[t]):
                        layer[z][1+r] = code(b & reply, parts[t+1])
            layers.append(layer)
        return dict(codes=[code(b, parts[0]) for b in self.blocks[0]], layers=layers)

    def identical(self, program):
        codes, layers = program["codes"], program["layers"]
        assert len(layers) == STEPS and all(len(layer) == K for layer in layers)
        assert all(type(z) is int and 0 <= z < K for z in codes)
        for layer in layers:
            for a, x, y, z in layer:
                assert type(a) is int and 0 <= a < 16
                assert all(type(q) is int and 0 <= q < K for q in (x, y, z))
        assert all(row[1:] == [0]*3 for row in layers[-1])
        same = []
        for block, initial in zip(self.blocks[0], codes, strict=True):
            for i in indices(block):
                z = initial
                for layer, (a, r) in zip(layers, self.traces[i], strict=True):
                    if layer[z][0] != a:
                        break
                    z = layer[z][1+r]
                else:
                    same.append(self.worlds[i])
        return sorted(same)


def constraints(case, cuts):
    """Necessary width inequalities. The first n variables select worlds.

    At a suffix node, different actions need disjoint codes. For one action
    the number of codes must dominate the need of *each* reply branch, since
    a deterministic transition cannot split a code on a common reply.
    Each row encodes sum(positive variables) - optional parent <= limit.
    """
    n = len(case.worlds)
    caps, rows = [1]*n, []

    def need(t, selected):
        actions = defaultdict(lambda: defaultdict(list))
        for i in selected:
            a, r = case.traces[i][t]
            actions[a][r].append(i)
        terms = []
        for branches in actions.values():
            parent = len(caps)
            caps.append(K)
            terms.append(parent)
            for child in branches.values():
                if t+1 == STEPS or len(child) == 1:
                    rows.extend(([i], parent, 0) for i in child)
                else:
                    rows.append((need(t+1, child), parent, 0))
        return terms

    for t in range(STEPS):
        rows.append((need(t, range(n)), None, K))
    for cut in cuts:
        selected = list(indices(case.mask(cut["boards"])))
        rows.append((selected, None, len(selected)-1))
    return caps, rows


def check_bound(case, cuts, proof, fixed=None):
    """Combine inequalities exactly, paying any residual from variable bounds."""
    caps, rows = constraints(case, cuts)
    scale, weights = proof["scale"], proof["weights"]
    assert type(scale) is int and scale > 0
    residual = [scale]*len(case.worlds) + [0]*(len(caps)-len(case.worlds))
    total = 0
    for weight, (terms, parent, limit) in zip(weights, rows, strict=True):
        assert type(weight) is int and weight >= 0
        total += weight*limit
        for i in terms:
            residual[i] -= weight
        if parent is not None:
            residual[parent] += weight
    if fixed is not None:
        board, value = fixed
        j = case.worlds.index(board)
        total += residual[j]*value
        residual[j] = 0
    total += sum(max(0, x)*cap for x, cap in zip(residual, caps, strict=True))
    assert total == proof["numerator"]
    return total // scale


def optimize(case, cuts, fixed=None, dual=False):
    """The floating-point solver only proposes selections and dual weights."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    from scipy.sparse import coo_matrix

    caps, rows = constraints(case, cuts)
    n = len(case.worlds)
    lower = [0]*len(caps)
    cost = np.array([-1]*n + [0]*(len(caps)-n))
    ri, ci, data, limits = [], [], [], []
    for j, (terms, parent, limit) in enumerate(rows):
        for i in terms:
            ri.append(j)
            ci.append(i)
            data.append(1)
        if parent is not None:
            ri.append(j)
            ci.append(parent)
            data.append(-1)
        limits.append(limit)
    matrix = coo_matrix((data, (ri, ci)))
    if dual:
        if fixed is not None:
            board, value = fixed
            j = case.worlds.index(board)
            lower[j] = caps[j] = value
        result = linprog(cost, matrix, limits, bounds=list(zip(lower, caps)), method="highs-ds")
        assert result.success
        weights = [Fraction(-float(x)).limit_denominator(10000) for x in result.ineqlin.marginals]
        scale = lcm(*(x.denominator for x in weights))
        return dict(scale=scale, weights=[int(x*scale) for x in weights],
                    numerator=round(-result.fun*scale))
    result = milp(cost, integrality=-cost, bounds=Bounds(lower, caps),
                  constraints=LinearConstraint(matrix, -np.inf, limits),
                  options={"time_limit": 10})
    assert result.success, result.message
    return sum(1 << i for i in range(n) if result.x[i] > 0.5)


def solve(planner):
    from scipy import __version__

    start = perf_counter()
    case = Replay(planner()[1])
    cuts = []
    proposals = []
    while True:
        mask = optimize(case, cuts)
        proposals.append([case.worlds[i] for i in indices(mask)])
        for t in range(STEPS-1):
            if case.partition(mask, t, t+2) is None:
                core = mask
                for i in indices(mask):
                    smaller = core ^ (1 << i)
                    if case.partition(smaller, t, t+2) is None:
                        core = smaller
                cuts.append(dict(depth=DEPTH+t, boards=[case.worlds[i] for i in indices(core)]))
                break
        else:
            parts = case.partition(mask, 0, STEPS)
            if parts is None:
                raise RuntimeError("Adjacent checks passed but the full partition failed")
            break
    independent = optimize(case, [], dual=True)
    # Board 29 is a post hoc split to obtain two small integer certificates.
    split = 29 if cuts else None
    proofs = [optimize(case, cuts, (split, value), dual=True) for value in (0, 1)] if cuts else []
    return dict(program=case.emit(parts), identical=mask.bit_count(), proposals=proposals,
                cuts=cuts, independent=independent, split=split, proofs=proofs,
                search=dict(scipy=__version__, milp_calls=len(proposals), lp_calls=1+len(proofs),
                            partition_nodes=case.visits, seconds=round(perf_counter()-start, 6)))


def audit(case, record):
    proposals, cuts = record["proposals"], record["cuts"]
    assert case.identical(record["program"]) == proposals[-1]
    assert len(proposals[-1]) == record["identical"]
    independent = check_bound(case, [], record["independent"])
    assert independent == len(proposals[0])
    for t in range(STEPS):
        assert case.partition(case.mask(proposals[0]), t, t+1) is not None
    for cut, candidate in zip(cuts, proposals[:-1], strict=True):
        assert set(cut["boards"]) <= set(candidate)
        mask, t = case.mask(cut["boards"]), cut["depth"]-DEPTH
        assert 0 <= t < STEPS-1
        assert case.partition(mask, t, t+2) is None
        for i in indices(mask):
            assert case.partition(mask ^ (1 << i), t, t+2) is not None
        for j in range(STEPS):
            assert case.partition(mask, j, j+1) is not None
    upper = independent
    if cuts:
        upper = max(check_bound(case, cuts, proof, (record["split"], value))
                    for value, proof in zip((0, 1), record["proofs"], strict=True))
    assert upper == record["identical"]
    return upper


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", action="store_true")
    args = parser.parse_args()
    records = ({key: solve(planner) for key, planner in PLANNERS.items()} if args.solve
               else json.loads(FILE.read_text("utf8")))
    for key, planner in PLANNERS.items():
        print(key, audit(Replay(planner()[1]), records[key]), records[key]["search"])
    if args.solve:
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_text(json.dumps(records, separators=(",", ":")) + "\n", "utf8")
