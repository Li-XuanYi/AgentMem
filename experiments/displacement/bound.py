"""Capacity audit for an isolated first-write-wins sandbox.

One item arrives at a time. An early write fixes the correct value, incurs one
unit of cost, and is hidden until that item's later action returns a bit.
These diagnostic policies must never be deployed against real services.
"""

from functools import lru_cache
from itertools import product


def capacities(radices, states):
    """F(k) for each suffix, in reverse chronological order."""
    if states < 1 or any(q < 2 for q in radices):
        raise ValueError("positive memory and at least two alternatives per item")
    row = [states]*(len(radices)+1)
    rows = [row]
    for q in reversed(radices):
        row = [min(states, m//q+(row[k-1] if k else 0)) for k, m in enumerate(row)]
        rows.append(row)
    return rows


def threshold(radices, states):
    return next(k for k, n in enumerate(capacities(radices, states)[-1]) if n)


def forward(radices, states):
    """Exact for any order of arrivals when queried in that same order."""
    volume = 1
    for k, q in enumerate(sorted(radices)):
        volume *= q
        if volume > states:
            return len(radices)-k
    return 0


def compile_code(radices, states):
    """One per-position menu. State is a rank, the environment bit is never saved."""
    if states < 1 or any(q < 2 for q in radices):
        raise ValueError("bad dimensions")
    costs = [0]*states
    stages = []
    for q in reversed(radices):
        keep = [(costs[j*q+q-1], 0, j) for j in range(states//q)]
        spent = [(costs[j]+1, 1, j) for j in range(states)]
        menu = sorted(keep+spent)[:states]
        stages.append([(flag, j) for _, flag, j in menu])
        costs = [v for v, _, _ in menu]
    return tuple(reversed(stages)), costs


def run(menus, radices, values, early, late):
    """The decoder sees only the rank and one response bit after each choice."""
    state = cost = 0
    for i, (menu, q, x) in enumerate(zip(menus, radices, values, strict=True)):
        flag, slot = menu[state]
        if flag:
            early(i, x)
            state = slot
            cost += 1
        else:
            state = slot*q+x
    for i in reversed(range(len(menus))):
        q = radices[i]
        flag = late(i, state % q)
        # Inverse transition is unique for reachable (receipt, state).
        parent = state if flag else state//q
        state = menus[i].index((int(flag), parent))
    if state:
        raise AssertionError("state not restored")
    return cost


def simulate(radices, states, values):
    menu, _ = compile_code(radices, states)
    cells = {}

    def late(i, choice):
        flag = i in cells
        cells.setdefault(i, choice)
        return flag
    cost = run(menu, radices, values, cells.__setitem__, late)
    return cost, tuple(cells[i] for i in range(len(menu)))


def brute(radices, states):
    """Independent relaxation: reveal the whole flag prefix to the encoder.

    Enumerate every early action at every reachable (old obligation, symbol).
    Histories with the same flag prefix and distinct unserved values cannot
    share the private state. No restriction on the decoder's observation order.
    """
    @lru_cache(None)
    def search(i, obligations):
        if obligations > states:
            return len(radices)+1
        if not obligations or i == len(radices):
            return 0
        inputs = list(product(range(obligations), range(radices[i])))
        best = len(radices)+1
        for flags in product((0, 1), repeat=len(inputs)):
            remaining = {pair for pair, f in zip(inputs, flags) if not f}
            already = {a for (a, _), f in zip(inputs, flags) if f}
            v = max(search(i+1, len(remaining)),
                    1+search(i+1, len(already)) if already else 0)
            best = min(best, v)
        return best
    return search(0, 1)


def audit():
    tests = streams = 0
    for n in range(1, 7):
        for qs in product((2, 3), repeat=n):
            for states in (1, 2, 3, 4):
                menus, costs = compile_code(qs, states)
                expected = threshold(qs, states)
                if brute(qs, states) != expected or expected != costs[0]:
                    raise AssertionError("search mismatch")
                tests += 1
                # Exhaustive streaming check with exactly the compiled transitions.
                highest = -1
                for values in product(*(range(q) for q in qs)):
                    spent, output = simulate(qs, states, values)
                    if output != values:
                        raise AssertionError("irrecoverable value")
                    highest = max(highest, spent)
                    streams += 1
                if highest != expected:
                    raise AssertionError("loose bound")
    return dict(cases=tests, streams=streams,
                binary=[dict(n=n, states=m, forward=forward([2]*n, m),
                             reverse=threshold([2]*n, m))
                        for n in (8, 16, 64, 256) for m in (1, 2, 4, 8, 16, 64)])
