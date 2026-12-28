"""Upper bounds for layered CountRecall controllers without correctness feedback.

Run from AgentMem with python -m experiments.recovery.blind.
Scores count correct decisions over all balanced decks. Only the final conversion
to expected return uses floating point. Optimizing a relaxation need not produce
an implementable controller.
"""
import json
from collections import Counter, defaultdict
from itertools import accumulate, combinations, product
from math import comb
from pathlib import Path

from .widths import ceiling, schedules


def suffix_table(n):
    """F[t,u][k] bounds hits at u given k codes before observation t.

    Fix all independent queries and random coins. For a fixed word v[t:u+1],
    each code at t determines one answer at u without feedback, hence at most
    one correct count x before t. For each word with j ones, the number of decks
    for x is C(t,x) C(2n-u-1,n-j-x). Rank within a word before summing words.
    Fixing more letters than v[t] only shrinks the possible x support, so every
    bound involving w_t saturates by min(t+1,2n-t). This caps the relaxation
    without requiring any actual states of a controller to be merged.
    """
    steps = 2*n - 1
    table = {}
    for t in range(steps):
        cap = min(t+1, 2*n-t)
        for u in range(t, steps):
            length, tail = u-t+1, steps-u
            gains = [0]*cap
            for j in range(length+1):
                multiplicity = comb(length, j)
                counts = [comb(t, x)*comb(tail, n-j-x)
                          for x in range(max(0, n-j-tail), min(t, n-j)+1)]
                for rank, count in enumerate(sorted(counts, reverse=True)):
                    gains[rank] += multiplicity*count
            table[t, u] = tuple(accumulate(gains, initial=0))
            assert table[t, u][-1] == comb(2*n, n)
    return table


def adjacent(table, steps, budget):
    """Exact DP for the relaxation using t=u and t=u-1 at each decision u."""
    states = {(1, 1): (table[0, 0][1], (1,))}
    for u in range(1, steps):
        next_states = {}
        current, previous = table[u, u], table[u-1, u]
        for (used, last), (value, widths) in states.items():
            limit = min(len(current)-1, budget-used-(steps-u-1))
            for w in range(1, limit+1):
                score = value + min(current[w], previous[last])
                key = used+w, w
                if key not in next_states or score > next_states[key][0]:
                    next_states[key] = score, widths+(w,)
        states = next_states
    return max(states.values())


def all_suffixes(table, steps, budget, seeds):
    """Maximize sum_u min_{t<=u} F[t,u][w_t] by integer branch and bound."""
    def objective(widths):
        return sum(min(table[t, u][widths[t]] for t in range(u+1))
                   for u in range(steps))

    rows = [table[u, u] for u in range(steps)]
    # Only a feasible allocation for the relaxation is needed to start pruning.
    candidates = [tuple(min(w, len(row)-1) for w, row in zip(shape, rows))
                  for shape in seeds]
    assert all(len(p) == steps and min(p) >= 1 and sum(p) <= budget for p in candidates)
    best = max((objective(p), p) for p in candidates)
    nodes = 0

    def visit(prefix, remaining, value, limits):
        nonlocal best, nodes
        nodes += 1
        t = len(prefix)
        if t == steps:
            if value > best[0]:
                best = value, prefix
            return

        # limits[u-t] is the minimum imposed by the already fixed widths.
        # Drop all constraints between future layers. Each clipped row is still
        # concave, so its first code plus the largest spare gains across all
        # rows bounds every completion of this prefix.
        spare = remaining - len(limits)
        upper = value
        gains = []
        for u, limit in enumerate(limits, t):
            row = rows[u]
            upper += min(row[1], limit)
            for k in range(1, len(row)-1):
                if row[k] >= limit:
                    break
                gains.append(min(row[k+1], limit) - row[k])
        if upper + sum(sorted(gains, reverse=True)[:spare]) <= best[0]:
            return

        choices = range(1, min(spare+2, len(rows[t])))
        for w in sorted(choices, key=lambda k: abs(k-best[1][t])):
            rest = [min(limit, table[t, u][w])
                    for u, limit in enumerate(limits[1:], t+1)]
            visit(prefix+(w,), remaining-w, value+min(limits[0], rows[t][w]), rest)

    visit((), budget, 0, [rows[0][-1]]*steps)
    assert objective(best[1]) == best[0]
    return best, nodes


def check_tiny(n):
    """Cross-check every suffix by deck enumeration and both optima by width enumeration."""
    steps = 2*n-1
    table = suffix_table(n)
    words = [tuple(int(i in ones) for i in range(2*n))
             for ones in combinations(range(2*n), n)]
    direct = {}
    # Include the full unconditional support to test saturation of the clipped rows.
    sizes = [min(t+1, 2*n-t+1) for t in range(steps)]
    for t in range(steps):
        for u in range(t, steps):
            groups = defaultdict(Counter)
            for word in words:
                groups[word[t:u+1]][sum(word[:t])] += 1
            for k in range(1, sizes[t]+1):
                hits = sum(count for group in groups.values()
                           for _, count in group.most_common(k))
                direct[t, u, k] = hits
                assert hits == table[t, u][min(k, len(table[t, u])-1)]
    enumerated = []
    for widths in product(*(range(1, size+1) for size in sizes)):
        def score(span):
            return sum(min(direct[t, u, widths[t]] for t in range(max(0, u-span), u+1))
                       for u in range(steps))
        enumerated.append((sum(widths), score(1), score(steps)))
    budgets = range(steps, sum(sizes)+1)
    for budget in budgets:
        pair = adjacent(table, steps, budget)
        full, _ = all_suffixes(table, steps, budget, [pair[1]])
        assert pair[0] == max(a for b, a, _ in enumerated if b <= budget)
        assert full[0] == max(f for b, _, f in enumerated if b <= budget)
    return dict(n=n, decks=len(words), shapes=len(enumerated), budgets=len(budgets))


def solve(n, bits, table):
    steps, budget = 2*n-1, 1 << bits
    shapes = schedules(n, bits)
    capacity = ceiling(n, shapes['mass'])
    pair = adjacent(table, steps, budget)
    full, nodes = all_suffixes(table, steps, budget, [*shapes.values(), pair[1]])
    assert full[0] <= pair[0] <= capacity
    decisions = comb(2*n, n)*steps

    def report(result):
        correct, widths = result
        return dict(correct_upper=correct, return_upper=2*correct/decisions-1,
                    relaxed_widths=widths, gap_to_capacity=capacity-correct,
                    return_gap_to_capacity=2*(capacity-correct)/decisions)

    return dict(bits=bits, capacity_correct=capacity, adjacent=report(pair),
                all_suffixes=report(full), search_nodes=nodes)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    checks = [check_tiny(n) for n in (1, 2, 3, 4)]
    n = 26
    table = suffix_table(n)
    bounds = [solve(n, bits, table) for bits in (7, 8, 9)]
    result = dict(n=n, decks=comb(2*n, n), steps=2*n-1, checks=checks, bounds=bounds)
    path = Path(__file__).parent / 'results' / 'blind.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8', newline='\n')
    for bound in bounds:
        print(bound['bits'], bound['adjacent']['correct_upper'],
              bound['all_suffixes']['correct_upper'], bound['all_suffixes']['return_upper'])
