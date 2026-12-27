"""Turn the inverse relation into a small table read from right to left."""

from itertools import product


def batch(program, memory, word):
    """Compose all old-digit maps in a chunk before touching the old data."""
    q, cells = memory
    updates = []
    for x in word:
        updates.append((program.emit[q][x], program.edit[q][x]))
        q = program.choose[q][x][1]
    tail = tuple(range(program.radix))
    add = []
    for digit, edit in reversed(updates):
        add.append(tail[digit])
        tail = tuple(tail[c] for c in edit)
    return q, tuple(tail[c] for c in cells) + tuple(reversed(add))


def reader(m, program):
    """Subset construction followed by quotienting equal residual readers."""
    identity = tuple(range(program.radix))
    pool = [frozenset((q, identity, v, v) for v in m.states) for q in m.states]
    lookup = {s: i for i, s in enumerate(pool)}
    rows, outputs = [], []
    for candidates in pool:  # also visits newly appended states
        values = {t for q, _, s, t in candidates if q == s == 0}
        if len(values) > 1:
            raise ValueError("reader is ambiguous")
        outputs.append(next(iter(values), -1))
        row = []
        for digit, bit in product(range(program.radix), (0, 1)):
            pre = set()
            for q, tail, v, t in candidates:
                for r, x in product(m.states, m.letters):
                    if (program.choose[r][x][1] != q or tail[program.emit[r][x]] != digit):
                        continue
                    update = tuple(tail[c] for c in program.edit[r][x])
                    for u in m.states:
                        if m.move[u][x][bit] == v:
                            pre.add((r, update, u, t))
            key = frozenset(pre)
            if key not in lookup:
                lookup[key] = len(pool)
                pool.append(key)
            row.append(lookup[key])
        rows.append(row)

    classes = [0] * len(rows)
    while True:
        groups = {}
        ids = []
        for out, row in zip(outputs, rows):
            signature = out, tuple(classes[i] for i in row)
            ids.append(groups.setdefault(signature, len(groups)))
        if ids == classes:
            return tuple(ids[q] for q in m.states), tuple(groups)
        classes = ids


def fast_read(table, memory, mask):
    q, cells = memory
    start, rows = table
    v = start[q]
    for c, b in zip(reversed(cells), reversed(mask), strict=True):
        v = rows[v][1][2 * c + b]
    if rows[v][0] < 0:
        raise ValueError("invalid memory")
    return rows[v][0]
