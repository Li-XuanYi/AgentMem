"""Integer counts of terminal state and observable query-response paths."""

from collections import Counter
from itertools import combinations, product

from .learn import Policy
from .upgrade import step


def optimum(policy, n, q, adaptive=True):
    # A signed count for each (observed terminal state, latent orientation word).
    counts = [Counter() for _ in policy.a]
    for w in product(range(2), repeat=n):
        for u in (0, 1):
            s = u
            for r in w:
                s = step(policy, s, r)
            counts[s][w] += (-1) ** (sum(w) + u)

    def tree(rows, choices, k):
        if not k:
            return abs(sum(rows.values()))
        return max(sum(tree({w: v for w, v in rows.items() if w[j] == r},
                            choices - {j}, k-1) for r in (0, 1)) for j in choices)

    if adaptive:
        score = sum(tree(rows, set(range(n)), q) for rows in counts)
    else:
        def fixed(keys):
            signed = Counter()
            for i, rows in enumerate(counts):
                for w, v in rows.items():
                    signed[i, tuple(w[j] for j in keys)] += v
            return sum(map(abs, signed.values()))

        score = max(fixed(keys) for keys in combinations(range(n), q))
    return score / 2 ** (n + 1)


def census():
    rows = list(product(range(3), repeat=3))
    best = {}
    for n, q in ((2, 0), (3, 0), (4, 0), (4, 1), (5, 1), (4, 2)):
        score = max(optimum(Policy(a, b, 0), n, q) for a, b in product(rows, repeat=2))
        best[str((n, q))] = [score, .75 ** ((n-q)//2)]
    return best


if __name__ == "__main__":
    print(census())
