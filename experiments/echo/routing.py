"""Infer routing in the coordinate system of future experiments."""

from itertools import product


class Unsupported(ValueError):
    pass


def partitions(r, q):
    """Surjective words, modulo renaming the q colors (restricted growth)."""
    def visit(row, used):
        if len(row) == r:
            if used == q:
                yield row
            return
        if r-len(row) < q-used:
            return
        for x in range(min(q, used+1)):
            yield from visit(row+(x,), max(used, x+1))
    yield from visit((), 0)


def patterns(d, q):
    """Shortest nonadaptive experiments for a constant or a permuted copy."""
    if not d:
        return [()]
    for r in range(max(2, q-1), d+q+1):
        tags = []
        for count in range(max(2, q-1), q+1):
            for tag in partitions(r, count):
                tags.append(tag)
                if len(tags) == d:
                    return list(zip(*tags))
    raise Unsupported("insufficient tags")


def canonical(xs):
    seen = {}
    return tuple(seen.setdefault(x, len(seen)) for x in xs)


def origin(source, result, q):
    """Find and decode the old coordinate or a constant for this live input."""
    if len(set(result)) == 1:
        return -1, result[0]
    hits = [i for i, col in enumerate(source) if canonical(col) == canonical(result)]
    if len(hits) != 1 or len(set(result)) < q-1:
        raise Unsupported("not a constant or a permuted old coordinate")
    i, = hits
    table = dict(zip(source[i], result, strict=True))
    if len(table) == q-1:
        last, = set(range(q))-set(table)
        table[last], = set(range(q))-set(result)
    return i, tuple(table[k] for k in range(q))


def infer_map(before, after, q):
    """Rows are tag trials, columns are addresses in the order tests expose them."""
    columns = list(zip(*before, strict=True))
    return tuple(origin(columns, col, q) for col in zip(*after, strict=True))


def unify(observed):
    """Merge the routing maps obtained under different values of the live state."""
    out = []
    for series in zip(*observed, strict=True):
        if all(i == -1 for i, _ in series):
            out.append((-1, tuple(v for _, v in series)))
        elif all(x == series[0] for x in series):
            out.append(series[0])
        else:
            raise Unsupported("routing depends on live data")
    return out


def fit(rows):
    """Infer output length and an affine source on the interior and both fringes.

    A branch is either a learned function of the live answer or an old index
    a*j+b*d+c followed by a learned permutation. Numbers of left/right
    exceptions are selected by shortest consistent fit.
    """
    sizes = [len(row) for row in rows]
    slope = sizes[-1]-sizes[-2]
    delta = sizes[-1]-slope*(len(rows)-1)
    if slope < 0 or any(n != max(0, slope*d+delta) for d, n in enumerate(sizes)):
        raise Unsupported("non-affine size")

    def branch(samples):
        if not samples:
            return None
        lookup = samples[0][3]
        if any(p != lookup for _, _, _, p in samples):
            return None
        if all(i < 0 for _, _, i, _ in samples):
            return (0, 0, 0, 0, lookup)
        if any(i < 0 for _, _, i, _ in samples):
            return None
        for a, b in product((1, 0, -1), (0, 1, -1)):
            c = samples[0][2]-a*samples[0][1]-b*samples[0][0]
            if all(a*j+b*d+c == i for d, j, i, _ in samples):
                return (1, a, b, c, lookup)
        return None

    if not any(sizes):
        return (0, 0, 0, 0, ())
    for extra in range(len(rows)-1):
        for left in range(extra+1):
            right = extra-left
            groups = [[] for _ in range(extra+1)]
            for d, row in enumerate(rows):
                for j, (idx, p) in enumerate(row):
                    k = segment(j, len(row), left, right)
                    groups[k].append((d, j, idx, p))
            rules = tuple(branch(g) for g in groups)
            if all(rules):
                return slope, delta, left, right, rules
    raise Unsupported("no consistent affine pieces")


def segment(j, n, left, right):
    if j < left:
        return j
    if j >= n-right:
        return left+1+(n-1-j)
    return left


def transform(rule, cells, live):
    slope, delta, left, right, rules = rule
    d = len(cells)
    n = max(0, slope*d+delta)
    out = []
    for j in range(n):
        old, a, b, c, table = rules[segment(j, n, left, right)]
        k = a*j+b*d+c
        if old and not 0 <= k < d:
            raise Unsupported("origin out of range")
        out.append(table[cells[k] if old else live])
    return out
