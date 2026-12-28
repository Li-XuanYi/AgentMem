"""Read-only deployment tables. The worker API accepts a message and new replies."""
from struct import Struct

_NODE = Struct("<BHHH")
_PTR = Struct("<H")
SEND = 1 << 15


def emit(prefix, depth, messages, trees):
    """Compile the writer and reader separately, sharing identical subtrees."""
    def pool():
        data, known = bytearray(), {}

        def add(a, targets):
            entry = _NODE.pack(a, *targets)
            if entry not in known:
                pos = len(data) // _NODE.size
                assert pos < SEND
                known[entry] = pos
                data.extend(entry)
            return known[entry]

        add(0, [0]*3)  # Undefined reply: click cell 0 thereafter.
        return data, add

    front, send = pool()
    back, read = pool()

    def before(h):
        if len(h) == depth:
            return SEND + messages.get(h, 0)
        if h not in prefix:
            return 0
        return send(prefix[h], [before(h + (v,)) for v in range(3)])

    def after(node):
        if node is None:
            return 0
        a, branches = node
        if None in branches:
            return read(a, [after(branches[None])] * 3)
        return read(a, [after(branches.get(v)) for v in range(3)])

    writer = _PTR.pack(before(())) + bytes(front)
    roots = b"".join(_PTR.pack(after(tree)) for tree in trees)
    return writer, (roots, bytes(back))


def writer_step(table, pointer):
    if pointer is None:
        pointer, = _PTR.unpack_from(table)
    return _NODE.unpack_from(table, _PTR.size + pointer * _NODE.size)


def restart(worker, message):
    return _PTR.unpack_from(worker[0], message * _PTR.size)[0]


def worker_step(worker, pointer):
    return _NODE.unpack_from(worker[1], pointer * _NODE.size)


def rollout(program, safe):
    """Evaluator only. Environment state is kept outside the worker."""
    writer, worker = program
    seen, moves, ticks = set(), [], 0
    handed, pointer = False, None
    for _ in range(14):
        if not handed and pointer is not None and pointer >= SEND:
            pointer = restart(worker, pointer - SEND)
            handed = True
        row = worker_step(worker, pointer) if handed else writer_step(writer, pointer)
        a = row[0]
        moves.append(a)
        if a not in safe:
            ticks -= 96
            break
        ticks += -7 if a in seen else 12
        seen.add(a)
        pointer = row[1 + safe[a]]
    return tuple(moves), ticks / 168, len(seen) == 14
