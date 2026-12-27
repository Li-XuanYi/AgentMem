"""Compile a future question without a reset, a reward model name or target labels."""

from collections import deque
from dataclasses import dataclass
from functools import cache
from itertools import combinations


def splits(n):
    # An unordered split has a unique representative that omits the last item.
    return range(1, 1 << (n-1))


def reach(machine, state):
    """All answer masks and a shortest legal suffix for each."""
    queue = deque([(state, ())])
    visited = {state}
    answers = {}
    while queue:
        q, w = queue.popleft()
        answers.setdefault(machine.answer(q), w)
        for a in range(len(state)):
            r = machine.advance(q, a)
            if r not in visited:
                visited.add(r)
                queue.append((r, w+(a,)))
    return answers


@dataclass(frozen=True)
class Test:
    port: int
    suffix: tuple
    mask: int
    no: object
    yes: object


def compile_test(tables, n, target, budget):
    """Return a complete decision tree, or None. Each port can be scored once."""
    if budget < 0:
        raise ValueError("negative budget")

    @cache
    def choose(worlds, ports, remaining):
        if not worlds & target:
            return 0
        if not worlds & ~target:
            return 1
        if not remaining:
            return None
        for i in ports:
            others = tuple(j for j in ports if i != j)
            for mask, word in tables[i].items():
                pos = worlds & mask
                neg = worlds ^ pos
                if not pos or not neg:
                    continue
                left = choose(neg, others, remaining-1)
                if left is None:
                    continue
                right = choose(pos, others, remaining-1)
                if right is not None:
                    return Test(i, word, mask, left, right)
        return None

    for k in range(budget+1):
        plan = choose((1 << n)-1, tuple(range(len(tables))), k)
        if plan is not None:
            return plan
    return None


def execute(plan, feedback):
    if plan is None:
        return None
    while isinstance(plan, Test):
        plan = plan.yes if feedback(plan.port, plan.suffix) else plan.no
    return plan


def packing(tables, n):
    """Retain a smallest set of checkpoints covering every one-bit question."""
    full = (1 << n)-1
    hits = {q: {i for i, tab in enumerate(tables) if q in tab or full ^ q in tab}
            for q in splits(n)}
    missing = next((q for q, keep in hits.items() if not keep), None)
    if missing is not None:
        return None, missing
    for count in range(1, len(tables)+1):
        for bank in combinations(range(len(tables)), count):
            if all(not h.isdisjoint(bank) for h in hits.values()):
                return bank, None
    raise AssertionError("the full bank was feasible")


def extend(machine, n, states, candidates):
    """Acquire extra branches in response to uncovered concepts during training."""
    tables = [reach(machine, s) for s in states]
    # Generate a new port from the shortest feasible prefix in the supplied menu.
    options = [(word, reach(machine, machine.stream(n, word))) for word in candidates]
    trace = []
    full = (1 << n)-1
    while True:
        bank, hole = packing(tables, n)
        if hole is None:
            return trace, bank
        missing = [q for q in splits(n) if all(q not in t and full ^ q not in t for t in tables)]
        feasible = [(sum(q in t or full ^ q in t for q in missing), -len(w), w, t)
                    for w, t in options if hole in t or full ^ hole in t]
        if not feasible:
            return trace+[(hole, None)], None
        _, _, word, chosen = max(feasible, key=lambda x: x[:3])
        trace.append((hole, word))
        tables.append(chosen)
