"""Feasible node exchanges across disjoint clock layers of a policy graph."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from random import Random

import numpy as np

from .machine import backward, completions, forward, policy_score, shift, solve_cell


@dataclass
class Edit:
    t: int
    i: int
    j: int  # -1 for splitting, otherwise i < j and j is removed
    arcs: tuple
    rows: tuple
    delta: int
    immediate: int
    frequency: int

    def record(self):
        return dict(t=self.t, i=self.i, j=self.j, arcs=self.arcs, delta=self.delta,
                    immediate=self.immediate, frequency=self.frequency,
                    rows=[a.tolist() for a in self.rows])


def incoming(graph, flow, t, target, ways, feedback):
    """A new branch can only take whole observable inbound edges."""
    result = []
    for z, cell in enumerate(graph[t-1]):
        for v, (guess, yes, no) in enumerate(cell):
            mass = shift(flow[t-1][z], v) * (ways > 0)
            if feedback:
                hit = np.arange(len(mass)) == guess
                for flag, dest, mask in ((1, yes, hit), (2, no, ~hit)):
                    if dest == target and (mass * mask).any():
                        result.append(((z, v, flag), mass * mask))
            else:
                assert yes == no
                if yes == target and mass.any():
                    result.append(((z, v, 0), mass))
    assert np.array_equal(sum((m for _, m in result), np.zeros_like(ways)), flow[t][target])
    return result


def partitions(size):
    if size < 2:
        return
    if size > 8:
        for j in range(size):
            yield (j,)
    else:
        for mask in range(1, 1 << (size-1)):
            yield tuple(j for j in range(size-1) if mask & (1 << j))


def edits(n, graph, feedback=True):
    C = completions(n)
    flow, tail = forward(n, graph), backward(n, graph)
    merges, splits = [], []
    for t in range(1, len(graph)):
        layer = graph[t]
        freq = flow[t] @ C[t]
        scores = (flow[t] * tail[t]).sum(axis=1)
        now = np.zeros(len(layer), dtype=np.int64)
        for v in range(2):
            guess = layer[:, v, 0]
            after = shift(flow[t], v)
            now += after[np.arange(len(layer)), guess] * C[t+1, guess]

        def solve(m):
            return solve_cell(m, tail[t+1], C[t+1], feedback)

        for i, j in combinations(range(len(layer)), 2):
            row, value, local = solve(flow[t][i] + flow[t][j])
            merges.append(Edit(t, i, j, (), (row,), int(value-scores[i]-scores[j]),
                               int(local-now[i]-now[j]), -int(freq[i]+freq[j])))
        for i in range(len(layer)):
            inbound = incoming(graph, flow, t, i, C[t], feedback)
            for subset in partitions(len(inbound)):
                part = sum(inbound[j][1] for j in subset)
                arcs = tuple(inbound[j][0] for j in subset)
                a, u, m = solve(flow[t][i] - part)
                b, v, r = solve(part)
                pop = int(part @ C[t])
                splits.append(Edit(t, i, -1, arcs, (a, b), int(u+v-scores[i]),
                                   int(m+r-now[i]), min(pop, int(freq[i])-pop)))
    return merges, splits


def apply(graph, edit):
    """No incoming edges are shared when the two edited layers differ by >=2."""
    t, i, j = edit.t, edit.i, edit.j
    out = list(graph)
    prev = out[t-1] = graph[t-1].copy()
    if j >= 0:
        out[t] = np.delete(graph[t], j, axis=0)
        dest = prev[:, :, 1:]
        dest[:] = np.where(dest == j, i, dest - (dest > j))
    else:
        out[t] = np.concatenate([graph[t], edit.rows[1][None, ...]])
        for z, v, flag in edit.arcs:
            if flag:
                assert prev[z, v, flag] == i
                prev[z, v, flag] = len(graph[t])
            else:
                assert np.all(prev[z, v, 1:] == i)
                prev[z, v, 1:] = len(graph[t])
    out[t][i] = edit.rows[0]
    return out


def proposals(merges, splits, attr, limit, sequential=False):
    """Enumerate top sums of local scores by a k-way merge."""
    m = sorted(range(len(merges)), key=lambda i: -getattr(merges[i], attr))
    s = sorted(range(len(splits)), key=lambda j: -getattr(splits[j], attr))
    if not s:
        return []
    if sequential:
        return [(m[0], j) for j in s if abs(merges[m[0]].t-splits[j].t) >= 2][:limit]

    def score(i, b):
        return -getattr(merges[i], attr) - getattr(splits[s[b]], attr)

    queue, result = [], []
    for i in m:
        heappush(queue, (score(i, 0), i, 0))
    while queue and len(result) < limit:
        _, i, b = heappop(queue)
        j = s[b]
        if abs(merges[i].t-splits[j].t) >= 2:
            result.append((i, j))
        if b+1 < len(s):
            heappush(queue, (score(i, b+1), i, b+1))
    return result


def random_pairs(merges, splits, limit):
    # Uniform sampling over legal pairs, without replacement or a large table.
    from collections import Counter
    hist = Counter(s.t for s in splits)
    legal = [len(splits)-sum(hist.get(m.t+d, 0) for d in (-1, 0, 1)) for m in merges]
    total = sum(legal)
    result = []
    for idx in Random(1646).sample(range(total), min(limit, total)):
        for i, count in enumerate(legal):
            if idx < count:
                break
            idx -= count
        for j, s in enumerate(splits):
            if abs(merges[i].t-s.t) >= 2:
                if idx == 0:
                    result.append((i, j))
                    break
                idx -= 1
    return result


def search(n, graph, feedback=True, limit=64):
    merges, splits = edits(n, graph, feedback)
    batches = dict(long=proposals(merges, splits, 'delta', limit),
                   one=proposals(merges, splits, 'immediate', limit),
                   frequency=proposals(merges, splits, 'frequency', limit),
                   sequential=proposals(merges, splits, 'delta', limit, True),
                   random=random_pairs(merges, splits, limit))
    original = policy_score(n, graph)
    memo, choices, record = {}, {}, {}
    for name, batch in batches.items():
        best, winner, chosen = original, None, graph
        for i, j in batch:
            a, b = merges[i], splits[j]
            candidate = apply(apply(graph, a), b)
            if (i, j) not in memo:
                memo[i, j] = policy_score(n, candidate)
            if memo[i, j] > best:
                best, winner, chosen = memo[i, j], (i, j), candidate
        row = dict(gain=best-original, evaluations=len(batch), winner=winner)
        if winner:
            i, j = winner
            a, b = merges[i], splits[j]
            assert policy_score(n, apply(graph, a)) == original+a.delta
            assert policy_score(n, apply(graph, b)) == original+b.delta
            row.update(merge=a.record(), split=b.record(), interaction=best-original-a.delta-b.delta,
                       immediate_sum=a.immediate+b.immediate)
        record[name], choices[name] = row, chosen
    audit = dict(merge_count=len(merges), split_count=len(splits),
                 distinct_pairs=len(memo), methods=record,
                 ranked={name: [[i, j, memo[i, j]-original,
                                 merges[i].delta + splits[j].delta,
                                 merges[i].immediate + splits[j].immediate]
                                for i, j in batch] for name, batch in batches.items()})
    return choices, audit
