"""Exact policy-graph evaluation and coordinate improvements for a binary stream.

The hidden distribution indexes a training-time calculation only. The deployed
controller reads one byte and (value, query), then branches on native feedback.
"""
from functools import cache
from math import comb
import numpy as np


@cache
def completions(n):
    """Number of full value sequences extending a prefix with x ones."""
    assert 1 <= n <= 26  # all counts and counts times horizon fit in int64
    return np.array([[comb(2*n-t, n-x) if 0 <= x <= t and n-x <= 2*n-t else 0
                      for x in range(n+1)] for t in range(2*n+1)], dtype=np.int64)


def starts(n):
    result = np.zeros((1, n+1), dtype=np.int64)
    result[0, 0] = 1
    return result


def initialize(n, widths, random=None):
    """Map the likely absolute count to the next layer's residue class.

    When widths change in the unsaturated region, this is a heuristic.
    """
    assert widths[0] == 1 and len(widths) == 2*n-1
    C = completions(n)
    graph = []
    for t, w in enumerate(widths):
        width_next = widths[t+1] if t+1 < len(widths) else 1
        layer = np.zeros((w, 2, 3), dtype=np.int64)
        for z in range(w):
            for v in range(2):
                feasible = [x for x in range(z, n+1, w)
                            if C[t, x] and x+v <= n and C[t+1, x+v]]
                if not feasible:
                    layer[z, v, 0] = max(0, t+1-n)
                    continue
                x = max(feasible, key=lambda i: comb(t, i)*int(C[t+1, i+v]))
                dest = (x+v) % width_next
                layer[z, v] = (x+v, dest, dest)
                if random is not None:
                    layer[z, v, 1:] = random.integers(width_next, size=2)
        graph.append(layer)
    return graph


def shift(mass, v):
    if v == 0:
        return mass
    out = np.zeros_like(mass)
    out[..., 1:] = mass[..., :-1]
    return out


def forward(n, graph, perfect=False):
    """Counts of reachable prefixes, without multiplying in suffix mass."""
    C = completions(n)
    flow = [starts(n)]
    for t, layer in enumerate(graph):
        width = len(graph[t+1]) if t+1 < len(graph) else 1
        next_flow = np.zeros((width, n+1), dtype=np.int64)
        x = np.arange(n+1)
        for v in range(2):
            a, right, wrong = layer[:, v, :].T
            hit = a[:, None] == x
            dest = np.where(hit, right[:, None], wrong[:, None])
            mass = shift(flow[-1], v) * (C[t+1] > 0)
            np.add.at(next_flow, (dest, x), mass * hit if perfect else mass)
        flow.append(next_flow)
    return flow


def evaluate_layer(layer, future, ways):
    """Return correct answers summed over all legal completions at this layer."""
    x = np.arange(len(ways))
    value = np.zeros((len(layer), len(ways)), dtype=np.int64)
    for v in range(2):
        a, right, wrong = layer[:, v, :].T
        hit = a[:, None] == x
        dest = np.where(hit, right[:, None], wrong[:, None])
        post = (hit * ways + future[dest, x]) * (ways > 0)
        value[:, :len(ways)-v] += post[:, v:]
    return value


def backward(n, graph):
    result = [None] * (len(graph)+1)
    result[-1] = np.zeros((1, n+1), dtype=np.int64)
    for t in reversed(range(len(graph))):
        result[t] = evaluate_layer(graph[t], result[t+1], completions(n)[t+1])
        result[t] *= completions(n)[t] > 0
    return result


def policy_score(n, graph):
    return int(backward(n, graph)[0][0, 0])


def solve_cell(mass, future, ways, feedback=True, old=None):
    """Joint PGI backup on one node. All entries are exact integer totals.

    The current color is observed before guessing. A correct answer uniquely
    identifies the post-event count. For a proposed guess g, subtract that
    row from the unconditional successor scores to obtain the failure branch.
    """
    size = len(ways)
    result = np.zeros((2, 3), dtype=np.int64)
    total = immediate = 0
    for v in range(2):
        weight = shift(mass, v) * (ways > 0)
        if not weight.any():
            result[v] = old[v] if old is not None else (int(np.argmax(ways > 0)), 0, 0)
            continue
        hit = weight * ways
        all_next = future @ weight
        if feedback:
            matched = future * weight
            missed = all_next[:, None] - matched
            scores = hit + matched.max(axis=0) + missed.max(axis=0)
            a = int(np.argmax(scores))
            r, b = int(matched[:, a].argmax()), int(missed[:, a].argmax())
        else:
            a = int(hit.argmax())
            r = b = int(all_next.argmax())
            scores = hit + all_next[r]
        # A guess with zero support is weakly dominated by answering a
        # positive-mass value and routing both observations identically.
        assert hit[a] > 0
        if old is not None:
            o, u, d = map(int, old[v])
            assert feedback or u == d
            old_value = hit[o] + all_next[d] + weight[o]*(future[u, o]-future[d, o])
            assert old_value <= scores[a]
            if old_value == scores[a]:
                a, r, b = o, u, d
        result[v] = (a, r, b)
        total += int(scores[a])
        immediate += int(hit[a])
    return result, total, immediate


def improve(n, graph, rounds=8, feedback=True):
    """Forward occupancy under old policy, full reverse sweep with new suffix."""
    graph = list(graph)
    scores = [policy_score(n, graph)]
    for _ in range(rounds):
        flow = forward(n, graph)
        future = np.zeros((1, n+1), dtype=np.int64)
        for t in reversed(range(len(graph))):
            ways = completions(n)[t+1]
            graph[t] = np.array([solve_cell(m, future, ways, feedback, old)[0]
                                 for m, old in zip(flow[t], graph[t])])
            future = evaluate_layer(graph[t], future, ways)
            future *= completions(n)[t] > 0
        scores.append(int(future[0, 0]))
        assert scores[-1] >= scores[-2]
    return graph, scores


def metric(n, correct):
    return 2*correct/((2*n-1)*comb(2*n, n)) - 1


def totals(n, graph):
    correct = policy_score(n, graph)
    clean = int(forward(n, graph, True)[-1].sum())
    return dict(widths=list(map(len, graph)), states=sum(map(len, graph)),
                correct=correct, perfect=clean, mean_return=metric(n, correct),
                perfect_rate=clean/comb(2*n, n))


def pack(graph, bits, force=False):
    """Flatten layers into a single table. The caller needs no external clock."""
    offset = 0
    table = []
    for t, layer in enumerate(graph):
        offset += len(layer)
        dest = offset if t+1 < len(graph) else 0
        for actions in layer:
            table.append([[t+1-int(a), int(a), dest+int(r), dest+int(r if force else b)]
                          for a, r, b in actions])
    assert len(table) <= 2**bits
    assert all(0 <= a <= (len(graph)+1)//2 and 0 <= b <= (len(graph)+1)//2
               and 0 <= r < len(table) and 0 <= d < len(table)
               for row in table for a, b, r, d in row)
    return table + [[[0, 0, 0, 0], [0, 0, 0, 0]] for _ in range(2**bits - len(table))]
