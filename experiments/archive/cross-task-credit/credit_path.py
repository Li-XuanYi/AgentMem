"""Online random-order memory credit on a fixed stream. Pure Python reference."""
from bisect import bisect_right
from itertools import combinations, permutations
from math import factorial, prod
from random import Random
import json


class Path:
    # Exact per sampled order, almost surely distinct uniform priorities.
    # For finite-precision implementations use a unique secondary random key.
    def __init__(self, initial):
        self.cuts = []
        self.tags = []
        self.states = [initial]
        self.calls = 0

    def apply(self, transform, priority=None, tag=None):
        if priority is None:
            start = 0
        else:
            start = bisect_right(self.cuts, priority)
            if start and self.cuts[start-1] == priority:
                raise ValueError("Priority tie")
            self.cuts.insert(start, priority)
            self.tags.insert(start, tag)
            self.states.insert(start + 1, self.states[start])
            start += 1
        cache = {}
        for j in range(start, len(self.states)):
            old = self.states[j]
            if old not in cache:
                cache[old] = transform(old)
            self.states[j] = cache[old]
        self.calls += len(cache)
        # Equal neighbours can never separate at the old cut under common updates.
        new = [self.states[0]]
        newcuts, tags = [], []
        for cut, name, state in zip(self.cuts, self.tags, self.states[1:]):
            if state != new[-1]:
                new.append(state)
                newcuts.append(cut)
                tags.append(name)
        self.states, self.cuts, self.tags = new, newcuts, tags

    def credit(self, score):
        values = {s: score(s) for s in set(self.states)}
        return {tag: values[b]-values[a] for tag, a, b in
                zip(self.tags, self.states, self.states[1:])}


def replay(initial, edits, team):
    m = initial
    for i, edit in enumerate(edits):
        if i in team:
            m = edit(m)
    return m


def subsets(n):
    return (set(c) for i in range(n+1) for c in combinations(range(n), i))


def shapley(values, k):
    answer = [0.] * k
    for group, val in values.items():
        n = len(group)
        if n < k:
            coeff = factorial(n)*factorial(k-n-1)/factorial(k)
            for i in set(range(k)) - group:
                answer[i] += coeff * (values[group | {i}] - val)
    return answer


def validate():
    ops = [lambda s: 1, lambda s: 2 if s == 1 else 0,
           lambda s: 0 if s == 2 else 1, lambda s: (s+2) % 3,
           lambda s: min(2, s+1), lambda s: 1 if s == 0 else s]
    n, g = len(ops), lambda s: [0, 3, -2][s]
    checks, telescopes = 0, 0
    for t in range(1, n+1):
        table = {frozenset(a): g(replay(0, ops[:t], a)) for a in subsets(t)}
        exact = shapley(table, t)
        sums = [0]*t
        for order in permutations(range(t)):
            line = Path(0)
            for i in range(t):
                line.apply(ops[i], order.index(i), i)
            credit = line.credit(g)
            for j, i in enumerate(order):
                delta = table[frozenset(order[:j+1])] - table[frozenset(order[:j])]
                assert delta == credit.get(i, 0)
                sums[i] += delta
                checks += 1
            assert sum(credit.values()) == g(line.states[-1])-g(line.states[0])
            telescopes += 1
        assert max(abs(sums[i]/factorial(t)-exact[i]) for i in range(t)) < 1e-12
    # Exhaust all accepted subsets. Integrate the polynomial exactly.
    v = {frozenset(a): g(replay(0, ops, a)) for a in subsets(n)}
    q = [.17,.35,.76,.53,.25,.83]
    def loss(rates):
        return sum(sum(((-1)**(len(a)-len(b))) * v[frozenset(b)]
                       for j in range(len(a)+1) for b in combinations(a,j))
                   * prod(rates[i] for i in a)/len(a) for a in subsets(n) if a)
    est = [0.]*n
    for accepted in subsets(n):
        prob = prod(q[i] if i in accepted else 1-q[i] for i in range(n))
        ids = sorted(accepted)
        local = {frozenset(a): v[frozenset(ids[i] for i in a)] for a in subsets(len(ids))}
        for i, credit in zip(ids, shapley(local, len(ids))):
            est[i] += prob * credit / q[i]
    error = 0.
    for i in range(n):
        a, b = q.copy(), q.copy()
        a[i] += 1e-5
        b[i] -= 1e-5
        error = max(error, abs(est[i]-(loss(a)-loss(b))/2e-5))
    assert error < 1e-8
    # Same terminal bank, different operations at fault.
    def example(seq):
        return shapley({frozenset(a): replay(0, seq, a) for a in subsets(2)}, 2)
    x, y = example([lambda s:1, lambda s:1]), example([lambda s:0, lambda s:1])
    assert x == [.5,.5] and y == [0.,1.]
    return dict(marginals=checks, permutations=telescopes, gradient_max_abs=error,
                identical_end_state_different_credit=[x,y])


def growth():
    # Toggle has exactly T live cuts. Simulate the other two with the real tracker.
    rng, runs = Random(109), 256
    rows, horizon = {}, 1024
    for _ in range(runs):
        reset, sticky = Path(0), Path(0)
        for i in range(1, horizon + 1):
            priority, bit = rng.random(), rng.getrandbits(1)
            reset.apply(lambda s:bit, priority, i)
            sticky.apply(lambda s:int(s or bit), priority, i)
            if i in [16,64,256,1024]:
                a = rows.setdefault(i, [0,0])
                a[0] += len(sticky.cuts)
                a[1] += len(reset.cuts)
    result = []
    for t, (a,b) in rows.items():
        expected = .5*sum(1/j for j in range(1,t+1))
        assert abs(b/runs-expected)<.55
        result.append(dict(t=t, sticky=a/runs, overwrite=b/runs,
                           overwrite_theory=expected, toggle_exact=t))
    # Verify worst-case directly, no approximate equality or forced reset.
    flip = Path(0)
    for i in range(horizon):
        flip.apply(lambda s:1-s, rng.random(), i)
    assert len(flip.cuts) == horizon
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    print(json.dumps(dict(exact=validate(),growth=growth()),indent=2))
