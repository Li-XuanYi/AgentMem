"""Matched ceilings for cyclic discovery and the forked parity benchmark."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from agentmem.join import Memory
from agentmem.loops import Loop, discover
from stream import Stream, certify, gaps, truth
from trials import Lab, audit, forked


class Exhausted(Exception):
    pass


def limited(query, available, batch):
    """Reject a call before drawing any of its pairs, including calibration."""
    def run(*args):
        if available() < batch:
            raise Exhausted
        return query(*args)
    return run


def canonical(moves, effects):
    """Reachable transition table in breadth-first order, labeled by action."""
    states = [0]
    table = []
    for i in states:
        for j in moves[i]:
            if j not in states:
                states.append(j)
        table.append((int(effects[i] >= 0), *(states.index(j) for j in moves[i])))
    return tuple(table)


def worlds():
    rng = np.random.default_rng(91527)
    seen = {canonical(*truth())}
    while len(seen) < 13:
        moves = rng.integers(4, size=(4, 2)).tolist()
        effects = rng.permutation([.8, .8, -.8, -.8]).tolist()
        key = canonical(moves, effects)
        gap = float(gaps(moves, effects, 4).min())
        if len(key) == 4 and key not in seen and gap >= .64:
            seen.add(key)
            yield dict(world=len(seen)-1, moves=moves, effects=effects, gap=gap)


def cyclic(world, moves, effects, seed, n, mode, cap):
    independent = mode == "independent-prefix"
    lab = Stream(moves, effects, np.random.default_rng(seed), n,
                 independent=independent, tail=0 if mode == "no-tail" else 4)
    row = dict(world=world, seed=seed, batch=n, mode=mode, cap=cap, moves=None,
               all_lengths=False, minimal=False, redundant=False, witness=None)
    remaining = lambda: cap - lab.count
    try:
        model = discover(limited(lab.distance, remaining, n),
                         limited(lab.calibrate, remaining, n), gap=.64, capacity=6)
    except Exhausted:
        row.update(status="budget")
    except OverflowError as exc:
        row.update(status="no-hit" if str(exc) == "no receipt" else "capacity")
    else:
        # Loop.run resolves zero estimates to +1. Match that rule in certify.
        labels = tuple(1 if v >= 0 else -1 for v in model.effects)
        witness = certify(moves, effects, Loop(model.moves, labels))
        exact = witness is None
        minimal = canonical(model.moves, labels) == canonical(moves, effects)
        excess = len(model.moves) - len(moves)
        assert not exact or (excess >= 0 and minimal == (excess == 0))
        assert not minimal or exact
        row.update(status="ok" if exact else "wrong", all_lengths=exact,
                   minimal=minimal, redundant=exact and excess > 0,
                   extra_states=excess if exact else None, witness=witness,
                   moves=model.moves, actions=labels)
    assert lab.count <= cap
    return dict(row, attempted=lab.count, hits=lab.hits)


def replay():
    # The original experiment had no overall ceiling. Six states imply at
    # most 2*6**2 comparisons and six calibrations, even off the correct path.
    for n, mode in [(2048, "route"), (2048, "independent-prefix"),
                    (16384, "route"), (16384, "independent-prefix"), (16384, "no-tail")]:
        for seed in range(32):
            yield cyclic(0, *truth(), seed, n, mode, 78*n)


def matched(machines):
    for m in machines:
        for seed in range(4):
            for n in (2048, 16384):
                for mode in ("route", "independent-prefix", "no-tail"):
                    yield cyclic(m["world"], m["moves"], m["effects"],
                                 1000*m["world"] + seed, n, mode, 30*n)


class ParityLab(Lab):
    """Family-specific requests. Return one signed aggregate per request."""

    def probe(self, branch, flip=None, mask=None):
        n = self.pairs
        self.total += n
        c = self.coins(n)
        x = y = self.task.layers[0][0, c]
        parity = np.zeros(n, dtype=np.int8)
        for i, layer in enumerate(self.task.layers[1:]):
            bit = self.coins(n)
            x = layer[x, bit]
            y = layer[y, bit ^ int(i == flip)]
            if mask is not None and mask[i]:
                parity ^= bit
        a, b = self.coins(n), self.coins(n)
        if mask is None:
            record = np.where(c == branch, 1-2*b, 0)
            r, s = self.settle(x, a), self.settle(y, a ^ b)
            return int((record*r*s).sum())
        # Gate action coupling by the *estimated* mask. Keep only action b.
        r = self.settle(x, np.where(c == branch, b ^ parity, a))
        self.settle(y, b)
        return int(((2*b-1)*r).sum())


def parity(d, probe):
    masks = [[int(probe(c, flip=i) < 0) for i in range(d)] for c in range(2)]
    signs = [1 if probe(c, mask=masks[c]) >= 0 else -1 for c in range(2)]
    layers = [((0, 2),)]
    for i in range(d):
        layers.append(tuple((j, j ^ masks[j//2][i]) for j in range(4)))
    return Memory(tuple(layers), tuple(v for s in signs for v in (s, -s)))


def forked_trials():
    d = 16
    for seed in range(8):
        task = forked(d, 23+seed, (-1)**seed)
        for n in (256, 2048):
            cap = 256*n
            for mode in ("route", "independent-prefix", "parity"):
                if mode == "parity":
                    lab = ParityLab(task, 891+seed, cap//(2*d+2))
                    model = parity(d, lab.probe)
                else:
                    lab = Lab(task, 891+seed, n, mode=mode, skip_delay=True)
                    lab.distance = limited(lab.distance, lambda: cap-lab.total, n)
                    lab.calibrate = limited(lab.calibrate, lambda: cap-lab.total, n)
                    try:
                        model = lab.learn(1.28, cap=6)
                    except Exhausted:
                        model, status = None, "budget"
                    except OverflowError as exc:
                        model = None
                        status = "no-hit" if str(exc) == "no usable pair" else "capacity"
                if model is not None:
                    score = audit(task, model)
                    status = "ok" if score["optimal"] else "wrong"
                    success = score["success"]
                else:
                    success = .5
                assert lab.total <= cap
                yield dict(seed=seed, mode=mode, batch=lab.pairs, cap=cap,
                           attempted=lab.total, status=status, success=success)


def summary(rows):
    groups = []
    for mode, cap in sorted({(r["mode"], r["cap"]) for r in rows}):
        runs = [r for r in rows if (r["mode"], r["cap"]) == (mode, cap)]
        counts = Counter(r["status"] for r in runs)
        out = dict(mode=mode, cap=cap, runs=len(runs), statuses=dict(counts),
                   mean_pairs=sum(r["attempted"] for r in runs)/len(runs))
        if "minimal" in runs[0]:
            for key in ("all_lengths", "minimal", "redundant"):
                out[key] = sum(r[key] for r in runs)
            assert out["minimal"] + out["redundant"] == out["all_lengths"]
        else:
            out["mean_success"] = sum(r["success"] for r in runs)/len(runs)
        groups.append(out)
    return groups


if __name__ == "__main__":
    machines = list(worlds())
    original = list(replay())
    results = list(matched(machines))
    fork = list(forked_trials())
    report = dict(machines=machines, replay=original, cyclic=results,
                  forked=fork, forked_summary=summary(fork),
                  replay_summary=summary(original), cyclic_summary=summary(results))
    target = Path(__file__).resolve().parents[2] / ".aris" / "matched.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")
