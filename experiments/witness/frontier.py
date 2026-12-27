"""Finite checks for the price of measuring an edit's own value exactly."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product

from .flow import Edge, compile_rule
from .repair import Repair, topology


def stage(i):
    # Pending, hit and idle nodes. 0 is the source and 1 the terminal.
    return (0 if not i else 5*i+2, 5*i+3, 5*i+4, 5*i+5)


def route(word):
    """Nonempty subsets of signed cues. Every path has exactly 2*n-1 edges."""
    n = len(word)
    last = max(i for i, x in enumerate(word) if x)
    for i, x in enumerate(word):
        a, v, wait, idle = stage(i)
        nxt, _, _, done = stage(i+1)
        if i > last:
            yield Edge(idle, 1 if i == n-1 else wait+2, "idle")
            if i < n-1:
                # Do not mix the post-completion path with a skipped cue.
                yield Edge(wait+2, done, "idle")
        elif x:
            yield Edge(a, 1 if i == n-1 else v, "+" if x == 1 else "-")
            if i < n-1:
                yield Edge(v, done if i == last else nxt, "end" if i == last else "reset")
        else:
            yield Edge(a, wait, "skip")
            yield Edge(wait, nxt, "skip")


def paths(n):
    for word in product((0, 1, -1), repeat=n):
        if any(word):
            yield word, tuple(route(word))


def population(n, noise=F(1, 20)):
    # The contamination law has every path in both arms and no vote signal.
    rows = defaultdict(lambda: [F(0), F(0)])
    epsilon = F(1, n*n)
    for word, path in paths(n):
        weight = epsilon/(2*(3**n-1))
        for e in path:
            for b in (0, 1):
                rows[e][b] += weight
        if sum(bool(x) for x in word) == 1:
            for b in (0, 1):
                rate = (1-noise) if ((sum(word) > 0) == bool(b)) else noise
                for e in path:
                    rows[e][b] += (1-epsilon)*rate/(2*n)
    return dict(rows)


def limited(path, budget):
    """Exact one-edge credit policy with at most budget split vertices.

    A positive contribution encodes twice the signed gain conditional on
    a positive vote. Outside the selected prefix the policy is neutral.
    """
    waiting = 0
    for t, e in enumerate(path):
        index = t//2
        if index >= budget+1:
            break
        if e.event in ("+", "-"):
            cue = 1 if e.event == "+" else -1
            if index == budget or t == len(path)-1:
                return cue
            waiting = cue
        elif e.event == "end":
            return waiting
        elif e.event == "reset":
            waiting = 0
    return 0


def run(n=5):
    flows = population(n)
    topology(flows)
    cut = compile_rule(flows)
    repair = Repair(flows, cut)
    exact = compile_rule(flows, exact=True)
    per_cue = (1-F(1, n*n))*F(9, 20)/n
    assert exact.bound == F(1, 2)-per_cue
    assert len(repair.split) == n-1
    gains = [F(0)]*n
    for word, path in paths(n):
        assert len(path) == 2*n-1
        assert all(a.v == b.u for a, b in zip(path, path[1:]))
        assert sum(repair.contributions(path)) == cut.decide(path)
        if sum(bool(x) for x in word) == 1:
            for budget in range(n):
                gains[budget] += per_cue*sum(word)*limited(path, budget)/2
    assert all(g == per_cue*(k+1) for k, g in enumerate(gains))
    return dict(cues=n, all_paths=3**n-1, split_vertices=len(repair.split),
                guaranteed_gain=float(F(1, 2)-cut.bound),
                exact_evaluable_gain_by_extra_state=list(map(float, gains)))
