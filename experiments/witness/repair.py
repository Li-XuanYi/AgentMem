"""Compile the smallest deterministic splits that make this overwrite rule auditable."""

from collections import defaultdict, deque


def topology(edges, source=0, sink=1):
    adj = defaultdict(list)
    indegree = defaultdict(int)
    for e in edges:
        adj[e.u].append(e)
        indegree[e.v] += 1
    nodes = set(indegree) | set(adj)
    if nodes-set(indegree) != {source} or nodes-set(adj) != {sink}:
        raise ValueError("expected one source and one sink")
    ready = deque([source])
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for e in adj[u]:
            indegree[e.v] -= 1
            if not indegree[e.v]:
                ready.append(e.v)
    if len(order) != len(nodes):
        raise ValueError("not a DAG")
    return order, adj


class Repair:
    """Find all mixed prefix/suffix switches and synthesize a future logger.

    The split is a change to the next cohort's *observations*. It cannot
    retroactively identify the exact value in a previously discarded log.
    """

    def __init__(self, edges, rule):
        order, adj = topology(edges)
        # Keep one synthetic representative of each reachable bit.
        before = defaultdict(dict)
        before[0][0] = ()
        for u in order:
            for edge in adj[u]:
                for bit, prefix in before[u].items():
                    after = rule.step(bit, edge)
                    before[edge.v].setdefault(after, prefix + (edge,))
        # True means at least one later overwrite. These are possibilities,
        # not estimates of which suffix actually occurred in a retired job.
        later = defaultdict(dict)
        later[1][False] = ()
        for u in reversed(order):
            for e in adj[u]:
                for erase, suffix in later[e.v].items():
                    later[u].setdefault(erase or rule.crosses(e), (e,) + suffix)
        self.rule = rule
        self.split = frozenset(u for u in order if len(before[u]) == len(later[u]) == 2)
        self.live = frozenset(u for u in order if True in later[u])
        self.known = {u: next(iter(prior)) for u, prior in before.items() if len(prior) == 1}
        self.challenges = {
            u: tuple(before[u][i] + later[u][j] for i in (0, 1) for j in (False, True))
            for u in self.split
        }

    def advance(self, private, edge):
        """Return next private child and a locally loggable contribution."""
        bit = private if edge.u in self.split else self.known.get(edge.u, 0)
        updated = self.rule.step(bit, edge)
        entry = edge.u in self.live and edge.v not in self.live
        return (updated if edge.v in self.split else 0), int(entry)*updated

    def contributions(self, path):
        state = 0
        for edge in path:
            state, term = self.advance(state, edge)
            yield term


def ambiguity_capsules(challenge):
    """Two equally weighted path pairs with identical edge counts."""
    first, second, third, fourth = challenge
    return (first, fourth), (second, third)
