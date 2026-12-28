"""Finite checks separate from the LoCoMo measurements."""
from collections import Counter
from itertools import combinations, permutations, product

from .slots import cut, depths, packed, reference


def sharp_examples(n=3):
    """Build a stream attaining the bound whenever it is positive."""
    verified = 0
    for base, other in product(product(range(3), repeat=n), repeat=2):
        for d in range(3):
            for j, target in enumerate(depths(base, other, d)):
                if not target:
                    continue
                done = False
                for a in range(j+1):
                    for h in range(j+1, n+1):
                        if not sum(other[j:h]):
                            continue
                        more = [h]*max(sum(base[h:]), sum(other[h:]))
                        fillers = [a]*sum(other[a:j])
                        start = len(more)+len(fillers)
                        types = more+fillers+[j]*(d+sum(other[j:h]))
                        order = range(len(types))
                        alt = [i for i in order if not start <= i < start+d]
                        needed = reference(alt, types, other)
                        if not needed or needed[-1] != len(types)-1:
                            continue
                        rejected = set(order)-set(reference(order, types, base))
                        depth = sum(types[i] == j for i in rejected)
                        if depth > target:
                            raise AssertionError("attainment exceeds theorem")
                        done |= depth == target
                assert done, (base, other, d, j, target)
                verified += 1
    return verified


def finite(n=3, length=5):
    checks = Counter()
    shapes = list(product(range(2), repeat=n))
    for base in shapes:
        families = [(other, d, depths(base, other, d)) for other in shapes for d in range(3)]
        for types in product(range(n), repeat=length):
            order = range(length)
            original = reference(order, types, base)
            for other, d, depth in families:
                winners, spare = cut(order, types, base, depth)
                assert winners == original
                retained = set(winners+spare)
                for omitted in combinations(order, d):
                    stream = [i for i in order if i not in omitted]
                    expected = reference(stream, types, other)
                    actual = cut([i for i in stream if i in retained], types, other)[0]
                    assert expected == actual
                    checks["interventions"] += 1
            # Include every permutation as a possible arrival order.
            for arrival in permutations(order):
                seen, carry = [], []
                for i in arrival:
                    seen.append(i)
                    full = cut(sorted(seen), types, base, [1]*n)
                    state = cut(sorted(carry+[i]), types, base, [1]*n)
                    assert state == full
                    carry = state[0]+state[1]
                    checks["updates"] += 1
    return dict(checks)


def separation(t):
    # First one t-unit record. Each small winner is followed by a blocked record.
    sizes = [t]
    for i in range(1, t+1):
        sizes.extend([1, t-i+1])
    order = list(range(len(sizes)))
    types = [int(k > 1) for k in sizes]
    slots, backups = cut(order, types, (t, 1), (1, 1))
    assert slots == packed(order, sizes, 2*t)
    union = set()
    for x in slots:
        without = packed(order, sizes, 2*t, x)
        if x:
            assert x+1 in without
        union.update(without)
        alt = reference(order, types, (t, 1), x)
        assert set(alt) <= set(slots+backups)
    extra = sum(sizes[i] for i in union-set(slots))
    assert extra == t*(t+1)//2
    return dict(budget=2*t, winners=len(slots), byte_greedy=extra,
                nested=sum(sizes[i] for i in backups))


if __name__ == "__main__":
    from experiments.fragment_index.data import save
    from .run import REPORTS
    report = dict(**finite(), tight=sharp_examples(),
                  matched=[separation(t) for t in (2, 4, 16, 64, 256, 1024)])
    print(report)
    save(REPORTS/"finite.json", report)
