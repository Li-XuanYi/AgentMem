"""Per-hypothesis streaming state complexity for interleaved failed comparisons."""
from itertools import combinations
from math import comb


def step(state, key, failure, budget):
    """A previous matched edge blocks the latest endpoint of this key."""
    cost, blocked = state
    if cost > budget:
        return state
    mask = 1 << key
    if not failure or blocked & mask:
        return cost, blocked & ~mask
    if cost == budget:
        return budget+1, 0
    return cost+1, blocked | mask


def required(keys, budget):
    if keys <= 0 or budget < 0:
        raise ValueError("invalid capacity")
    return 1+sum(sum(comb(keys, j) for j in range(min(i, keys)+1))
                 for i in range(budget+1))


def minimal(keys, budget):
    """Independent DFA refinement with acceptance as the only observation."""
    todo = [(0, 0)]
    successors = {}
    while todo:
        q = todo.pop()
        if q in successors:
            continue
        successors[q] = [step(q, a, b, budget) for a in range(keys) for b in (False, True)]
        todo.extend(successors[q])
    labels = {q: int(q[0] > budget) for q in successors}
    while True:
        classes = {}
        refined = {}
        for q, edges in successors.items():
            t = (labels[q], *(labels[e] for e in edges))
            refined[q] = classes.setdefault(t, len(classes))
        if len(classes) == len(set(labels.values())):
            return len(successors), len(classes)
        labels = refined


def exact(bits):
    """Brute-force event erasure on a single key path."""
    for k in range(len(bits)+2):
        for erased in combinations(range(len(bits)+1), k):
            if all(not bad or j in erased or j+1 in erased for j, bad in enumerate(bits)):
                return k
    raise AssertionError("no cover")


def main():
    from .assets import REPORTS, put
    tests = {}
    for keys in range(1, 10):
        for budget in range(9):
            total, classes = minimal(keys, budget)
            if total != classes or total != required(keys, budget):
                raise AssertionError("not minimal")
            tests[f"{keys}_{budget}"] = total
    print(len(tests), tests["3_1"], tests["9_8"])
    put(REPORTS/"monitor.json", tests)


if __name__ == "__main__":
    main()
