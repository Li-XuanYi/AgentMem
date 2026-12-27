"""Learn a one-bit memory and a post-hoc audit from one transition per job.

Training sees a public layered multigraph, signed terminal feedback and a
randomly selected old transition per job. No paired path logs are required.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import log, sqrt


@dataclass(frozen=True, order=True)
class Edge:
    u: int
    v: int
    event: str = ""


@dataclass(frozen=True)
class Receipt:
    edge: Edge
    # Inverse probability that this occurrence was selected.
    weight: float
    vote: int


def receipt(path, action, success, rng):
    """Fairly randomized binary action, with outcome coded as success/failure."""
    if action not in (0, 1) or success not in (0, 1):
        raise ValueError("expected binary trial")
    return Receipt(rng.choice(path), len(path), action if success else 1-action)


def marginal(samples):
    flows = defaultdict(lambda: [0, 0])
    for r in samples:
        flows[r.edge][r.vote] += r.weight
    return dict(flows)


def mincut(capacity, source, sink):
    """Edmonds-Karp on directed edges. Parallel edges keep separate votes."""
    if source == sink:
        raise ValueError("source and sink must be distinct")
    adj = defaultdict(list)
    used = {e: 0 for e in capacity}
    for e, value in capacity.items():
        if e.u == e.v or value < 0:
            raise ValueError("invalid edge")
        adj[e.u].append((e, 1, e.v))
        adj[e.v].append((e, -1, e.u))

    def available(e, direction):
        return capacity[e] - used[e] if direction == 1 else used[e]

    while True:
        parent = {source: None}
        work = deque([source])
        while work and sink not in parent:
            u = work.popleft()
            for e, direction, v in adj[u]:
                if v not in parent and available(e, direction) > 0:
                    parent[v] = (u, e, direction)
                    work.append(v)
        if sink not in parent:
            return frozenset(parent), used
        v, path = sink, []
        while v != source:
            v, e, direction = parent[v]
            path.append((e, direction))
        amount = min(available(e, d) for e, d in path)
        for e, direction in path:
            used[e] += direction*amount


@dataclass
class Rule:
    inside: frozenset
    writes: dict
    bound: float
    common: dict

    def crosses(self, edge):
        return edge.u in self.inside and edge.v not in self.inside

    def step(self, bit, edge):
        # Every valid source-sink path must leave the chosen set. The last
        # crossing overwrites the decision. No separate 'armed' flag.
        return self.writes.get(edge, 0) if self.crosses(edge) else bit

    def decide(self, path):
        bit = 0
        for e in path:
            bit = self.step(bit, e)
        return bit

    def penalty(self, row):
        return row.weight if self.crosses(row.edge) and self.writes.get(row.edge, 0) != row.vote else 0


def compile_rule(flows, source=0, sink=1, support=(), *, exact=False):
    """With exact masses, optimal worst risk over all path decompositions.

    With empirical inputs this is only a proposal. It needs fresh audits.
    Missing labels get a zero-cost default at fit time, not at audit time.
    """
    counts = {e: (0, 0) for e in support}
    counts.update(flows)
    if any(min(ab) < 0 for ab in counts.values()):
        raise ValueError("negative mass")
    cap = {e: min(ab) for e, ab in counts.items()}
    if exact:
        # A precedence-closed cut is crossed exactly once. Reverse arcs
        # enforce the closure; only the estimated cut cost is needed here.
        barrier = 1 + sum(cap.values())
        cap.update({Edge(e.v, e.u): barrier for e in counts})
    inside, used = mincut(cap, source, sink)
    if exact:
        used = {}
    writes = {e: int(b > a) for e, (a, b) in counts.items()
              if e.u in inside and e.v not in inside}
    return Rule(inside, writes, sum(min(counts[e]) for e in writes), used)


def split_paths(flow, source=0, sink=1):
    """Decompose exact nonnegative conserved flows on a finite DAG."""
    rest = dict(flow)
    adj = defaultdict(list)
    for e, value in rest.items():
        if value < 0:
            raise ValueError("negative flow")
        adj[e.u].append(e)
    paths = []
    while any(rest.values()):
        u, path, seen = source, [], set()
        while u != sink:
            if u in seen:
                raise ValueError("cycle")
            seen.add(u)
            e = next((e for e in adj[u] if rest[e] > 0), None)
            if e is None:
                raise ValueError("non-conserved flow")
            path.append(e)
            u = e.v
        amount = min(rest[e] for e in path)
        for e in path:
            rest[e] -= amount
        paths.append((tuple(path), amount))
    return paths


def hard_world(flows, rule, source=0, sink=1):
    """Construct an adversarial completion. Never call on noisy row counts."""
    if not rule.common:
        raise ValueError("requires the common flow of an unrestricted cut")
    shared = split_paths(rule.common, source, sink)
    return [shared + split_paths({e: ab[b] - rule.common.get(e, 0)
                                  for e, ab in flows.items()}, source, sink)
            for b in (0, 1)]


def audit(rule, rows, max_weight, delta=.05):
    """Independent receipts only. A distribution-free one-sided risk bound."""
    if not rows or not 0 < delta < 1 or max_weight <= 0:
        raise ValueError("invalid audit")
    if any(r.weight > max_weight or r.weight < 1 for r in rows):
        raise ValueError("out of range")
    mean = sum(rule.penalty(r) for r in rows) / len(rows)
    return min(1., mean + max_weight*sqrt(log(1/delta)/(2*len(rows))))
