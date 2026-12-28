"""Exact finite controller costs on a fixed target queue, excluding shared navigation."""
from sys import getsizeof

from .compact import compile_table
from .plans import guarantees, indices, select

KINDS = ("ball", "box", "key", "door")
COLORS = (None, "red", "green", "blue", "purple", "yellow", "grey")
SHAPES = ((1,), (2,), (1, 1), (1, 2), (2, 1), (2, 2))


def width(n):
    return (n-1).bit_length()


def alphabet(task):
    # At most four named predicates. Each wildcard admits an unnamed color.
    return tuple(sorted({0, *guarantees(task)}))


def machine(task, mode):
    inputs = alphabet(task)
    todo = [task.start]
    delta, outputs = {}, {}
    while todo:
        s = todo.pop()
        if not s or s in outputs:
            continue
        outputs[s] = select(task, s, mode)[0]
        for x in inputs:
            t = task.advance(s, x)
            delta[s, x] = t
            todo.append(t)
    table = compile_table(task.start, inputs, outputs, delta)
    return inputs, outputs, delta, table


def emit(task, table, inputs):
    """Serialize static task, controller and live state together, low bits first."""
    shape = tuple(g.bit_count() for g in task.groups)
    n = len(task.targets)
    count = len(table["actions"])
    fields = [(SHAPES.index(shape), 3)]
    for kind, color in task.targets:
        fields.extend(((KINDS.index(kind), 2), (COLORS.index(color), 3)))
    fields.append((count, 3))
    for head, row in zip(table["actions"], table["transitions"], strict=True):
        assert len(row) == len(inputs)
        fields.append((head, width(n)))
        fields.extend((s, width(count)) for s in row)
    fields.append((0, width(count)))
    word = bits = 0
    for value, size in fields:
        assert 0 <= value < 1 << size
        word |= value << bits
        bits += size
    return word.to_bytes((bits+7)//8, "little"), bits


def tick(packet, column):
    """Read the current dispatch and replace only the final register."""
    word = int.from_bytes(packet, "little")
    n = sum(SHAPES[word & 7])
    labels = [(word >> (3+5*i)) & 31 for i in range(n)]
    # One input column per distinct descriptor, plus "no match".
    m = len(set(labels)) + 1
    fixed = 3+5*n
    count = (word >> fixed) & 7
    size, action = width(count), width(n)
    row = action + m*size
    end = fixed+3+count*row
    q = (word >> end) & ((1 << size)-1)
    start = fixed+3+q*row
    head = (word >> start) & ((1 << action)-1)
    after = (word >> (start+action+column*size)) & ((1 << size)-1)
    word = (word & ((1 << end)-1)) | (after << end)
    return head, word.to_bytes(len(packet), "little")


def audit(task, mode):
    inputs, outputs, delta, table = machine(task, mode)
    packet, bits = emit(task, table, inputs)
    states = len(table["blocks"])
    todo, visited = [(task.start, packet)], set()
    while todo:
        s, data = todo.pop()
        if not s or (s, data) in visited:
            continue
        visited.add((s, data))
        for j, x in enumerate(inputs):
            head, after = tick(data, j)
            assert head == outputs[s]
            todo.append((delta[s, x], after))
    assert {s for s, _ in visited} == set(outputs)
    assert len({p for _, p in visited}) == states
    n = len(task.targets)
    raw_bits = 3+5*n+n
    return dict(live=len(outputs), states=states, lower=table["lower"],
                qbits=width(states), raw_bits=raw_bits, table_bits=bits,
                packed=len(packet), raw_packed=(raw_bits+7)//8,
                python_bytes=getsizeof(packet),
                raw_python_bytes=getsizeof(bytes((raw_bits+7)//8)),
                overlap=sum(map(len, table["blocks"])) > len(outputs),
                heads=len(set(outputs.values())))
