"""Exact three-step check of two freely timed contacts on the minimal writer."""
import json
from itertools import combinations, product


SIGNS = (-1, 1)
WORDS = tuple(product(SIGNS, repeat=3))


def minimal_writer(f):
    """Each state is a distinct centered suffix table. All entries and d use units of 1/8."""
    rows = [tuple(8*x - sum(f) for x in f)]
    writer, gains = [], []
    for _ in range(3):
        children, edges, effects = {}, [], []
        for row in rows:
            half = len(row)//2
            d, remainder = divmod(sum(row[half:]), half)
            assert remainder == 0
            effects.append(d)
            # The two conditional means of this centered row are -d and d.
            left = tuple(x+d for x in row[:half])
            right = tuple(x-d for x in row[half:])
            edges.append((children.setdefault(left, len(children)),
                          children.setdefault(right, len(children))))
        writer.append(edges)
        gains.append(effects)
        rows = children.keys()
    return writer, gains


def response(f, writer, i, j, a, b):
    """Compute 8 E[U V f] by replaying the independent coins through the writer."""
    total = 0
    for coins in WORDS:
        state = index = 0
        for t, x in enumerate(coins):
            if t == i:
                x *= a[state]
            if t == j:
                x *= b[state]
            bit = int(x > 0)
            index = 2*index + bit
            state = writer[t][state][bit]
        total += coins[i]*coins[j]*f[index]
    return total


def additive(f):
    """Recover a candidate affine map from the origin and the three single flips."""
    return all(y == f[0] + sum(f[k]-f[0] for k in (1, 2, 4) if x & k)
               for x, y in enumerate(f))


def verify():
    tasks = no_copy = gap_only = one_copy = first_or_constant = 0
    for f in product((-1, 0, 1), repeat=8):
        tasks += 1
        writer, gains = minimal_writer(f)
        best = {}
        for i, j in combinations(range(3), 2):
            best[i, j] = max(response(f, writer, i, j, a, b)
                             for a in product(SIGNS, repeat=len(writer[i]))
                             for b in product(SIGNS, repeat=len(writer[j])))
        assert (max(best.values()) > 0) == (not additive(f)), (f, best)
        if max(best.values()) > 0:
            no_copy += 1
            gap_only += best[0, 1] == best[1, 2] == 0
            continue

        assert all(len(layer) == 1 for layer in writer)
        # Duplicate the sole state just before j to remember the preceding decision.
        for j in (1, 2):
            split = writer.copy()
            split[j-1] = [(0, 1)]
            split[j] = writer[j]*2
            gain = max(response(f, split, j-1, j, (1,), b) for b in ((-1, 1), (1, -1)))
            assert gain == abs(gains[j][0]), (f, j, gain)
        if gains[1][0] or gains[2][0]:
            one_copy += 1
        else:
            first_or_constant += 1
    return dict(tasks=tasks, nonadditive_no_copy=no_copy, of_which_gap_only=gap_only,
                additive_one_copy=one_copy, first_only_or_constant=first_or_constant)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
