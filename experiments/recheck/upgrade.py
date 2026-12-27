"""Reuse earlier policies as tests without querying environment labels."""

from collections import deque
from dataclasses import dataclass
from itertools import product


def step(p, x, r):
    return p.a[p.b[x]] if r else p.b[p.a[x]]


def run(p, x, w):
    for r in w:
        x = step(p, x, r)
    return x


def conflict(old, new):
    """Two different initial cues. All queryable receipts are identical."""
    todo = deque([(0, 1, 0, 1, ())])
    seen = set()
    while todo:
        i, j, k, l, w = todo.popleft()
        if (i, j, k, l) in seen:
            continue
        seen.add((i, j, k, l))
        for r in range(2):
            a, b = step(old, i, r), step(old, j, r)
            c, d = step(new, k, r), step(new, l, r)
            if a == b and new.read(c) != new.read(d):
                return w + (r,)
            todo.append((a, b, c, d, w + (r,)))
    return None


def closure(start, successors):
    todo, seen = list(start), set()
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo.extend(successors(x))
    return seen


def renewable(old, new, max_length=4):
    """Find repeatable alternatives differing at a single receipt."""
    for r in range(2):
        base = {step(old, u, r) for u in range(2)}
        for n in range(1, max_length + 1):
            for left in product(range(2), repeat=n):
                for j in range(n):
                    if left[j]:
                        continue
                    right = left[:j] + (1,) + left[j+1:]
                    if not all(run(old, s, left) == run(old, s, right) in base
                               for s in base):
                        continue
                    chunks = left, right
                    # Flip one chunk after any number of earlier choices.
                    before = closure([step(new, u, r) for u in range(2)],
                                     lambda s: [run(new, s, w) for w in chunks])
                    forks = [(run(new, s, left), run(new, s, right)) for s in before]
                    # A common future must never mask the changed prediction.
                    after = closure(forks, lambda pair: [
                        tuple(run(new, x, w) for x in pair) for w in chunks])
                    if all(new.read(x) != new.read(y) for x, y in after):
                        return r, left, right
    return None


@dataclass(frozen=True)
class Joint:
    a: tuple
    b: tuple
    entry: tuple
    labels: tuple


def residuals(policies):
    """Minimize the post-block joint machine. No empty output is required."""
    def successors(x):
        return tuple(tuple(step(p, s, r) for p, s in zip(policies, x)) for r in range(2))

    starts = [(u,) * len(policies) for u in range(2)]
    nodes = sorted(closure([y for x in starts for y in successors(x)], successors))
    labels = {x: tuple(p.read(s) for p, s in zip(policies, x)) for x in nodes}
    colors = dict.fromkeys(nodes, 0)
    while True:
        ids, refined = {}, {}
        for x in nodes:
            key = labels[x], tuple(colors[s] for s in successors(x))
            refined[x] = ids.setdefault(key, len(ids))
        if colors == refined:
            break
        colors = refined
    rows = {colors[x]: tuple(colors[y] for y in successors(x)) for x in nodes}
    outputs = {colors[x]: labels[x] for x in nodes}
    entry = []
    for x in starts:
        pair = tuple(colors[y] for y in successors(x))
        if pair not in rows.values():
            rows[len(rows)] = pair
            outputs[len(outputs)] = None
        entry.append(next(i for i in rows if rows[i] == pair))
    return tuple(rows.values()), tuple(entry), tuple(outputs.values())


def install(*policies):
    """Factor learned block transitions into two event functions.

    Search uses one code per residual. Optimality in the pilot comes
    from a separate lower bound allowing duplicate representations.
    """
    rows, entry, labels = residuals(policies)
    k = len(rows)
    for n in range(k, 2 * k + 1):
        a, b = [-1] * n, [-1] * n

        def solve(i):
            if i == 2 * k:
                return True
            x, r = divmod(i, 2)
            y = rows[x][r]
            first, second = (b, a) if r else (a, b)
            for mid in range(n):
                if first[x] in (-1, mid) and second[mid] in (-1, y):
                    before = first[x], second[mid]
                    first[x], second[mid] = mid, y
                    if solve(i + 1):
                        return True
                    first[x], second[mid] = before
            return False

        if solve(0):
            return Joint(tuple(max(0, x) for x in a), tuple(max(0, x) for x in b),
                         entry, labels)
    raise AssertionError("A fresh intermediate per residual always suffices")
