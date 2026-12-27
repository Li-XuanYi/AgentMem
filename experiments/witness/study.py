"""Synthetic separation, adversarial completion and sparse audits."""

from collections import defaultdict
from fractions import Fraction as F
import json
from random import Random

from .flow import Edge, compile_rule, hard_world, audit, receipt, marginal


def graph(n):
    """Old monitor with public clock and a resettable presence flag."""
    edges = []
    for i in range(n):
        # Use separate numeric ranges for pre/post event nodes.
        a, b = 4*i+2, 4*i+3
        a = 0 if i == 0 else a
        x, z = 4*i+4, (1 if i == n-1 else 4*i+5)
        edges.extend([Edge(a, z, "p"), Edge(a, z, "n")])
        if i > 0:
            edges.append(Edge(b, z))
        if i < n-1:
            edges.extend([Edge(a, x), Edge(x, 4*i+6),
                          Edge(z, 4*i+6), Edge(z, 4*i+7)])
    return edges


def outgoing(edges):
    adj = defaultdict(list)
    for e in edges:
        adj[e.u].append(e)
    return adj


def unique_path(adj, index, vote):
    """One informative event, no reset."""
    path = []
    while not path or path[-1].v != 1:
        u = path[-1].v if path else 0
        tick = len(path)//2
        event = ("p" if vote else "n") if len(path) % 2 == 0 and tick == index else ""
        choices = [e for e in adj[u] if e.event == event]
        path.append(choices[-1])
    return tuple(path)


def world(n, epsilon=None, noise=F(1, 20)):
    """Exact occupancy from a single-cue mixture and full-support contamination."""
    epsilon = F(1, n**2) if epsilon is None else epsilon
    edges = graph(n)
    adj = outgoing(edges)
    flows = {e: [F(0), F(0)] for e in edges}
    for b in (0, 1):
        for j in range(n):
            for observed in (b, 1-b):
                weight = (1-noise if observed == b else noise)*(1-epsilon)/(2*n)
                for e in unique_path(adj, j, observed):
                    flows[e][b] += weight
        mass = {0: epsilon/2}
        for _ in range(2*n-1):
            nxt = defaultdict(F)
            for u, v in mass.items():
                for e in adj[u]:
                    flows[e][b] += v/len(adj[u])
                    nxt[e.v] += v/len(adj[u])
            mass = nxt
        assert mass[1] == epsilon/2
    return flows


def risk(decomposition, rule):
    return sum(w for b, paths in enumerate(decomposition)
               for path, w in paths if rule.decide(path) != b)


def exact_case(n):
    flows = world(n)
    robust = compile_rule(flows)
    exact = compile_rule(flows, exact=True)
    assert robust.bound == risk(hard_world(flows, robust), robust)
    eps = F(1, n*n)
    gap = (1-eps)*F(9, 20)/n
    assert exact.bound == F(1, 2)-gap
    return dict(cues=n, length=2*n-1, exact_gain=float(gap),
                safe_gain=float(F(1, 2)-robust.bound),
                ratio=float((F(1, 2)-robust.bound)/gap),
                writes=len(robust.writes))


def sample_case(n=8, jobs=20000, seed=91):
    rng = Random(seed)
    edges = graph(n)
    adj = outgoing(edges)
    paths = {(j, x): unique_path(adj, j, x) for j in range(n) for x in (0, 1)}

    def trial():
        a = rng.randrange(2)
        if rng.random() < 1/n**2:
            route = []
            u = 0
            while u != 1:
                e = rng.choice(adj[u])
                route.append(e)
                u = e.v
            success = rng.randrange(2)
        else:
            bit = rng.randrange(2)
            route = paths[rng.randrange(n), bit]
            success = int(bit == a) ^ int(rng.random() < .05)
        return receipt(route, a, success, rng)

    train = [trial() for _ in range(jobs)]
    rule = compile_rule(marginal(train), support=edges)
    check = [trial() for _ in range(jobs)]
    upper = audit(rule, check, 2*n-1)
    actual = world(n)
    population = sum(v[1-rule.writes.get(e, 0)] for e, v in actual.items() if rule.crosses(e))
    return dict(jobs_per_split=jobs, seed=seed, cues=n, rows_per_job=1,
                train_error_bound_estimate=rule.bound/jobs, audit_upper_95=upper,
                population_certificate=float(population), writes=len(rule.writes))


if __name__ == "__main__":
    print(json.dumps(dict(exact=[exact_case(n) for n in (2, 4, 8, 16, 32, 64)],
                          sparse=sample_case()), indent=2))
