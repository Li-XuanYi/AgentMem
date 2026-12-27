"""Matched checkpoint streams. Timings are local medians, not model inference costs."""

import json
import platform
import random
import struct
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .compiler import compile_rule
from .learn import learn
from .reader import batch, fast_read, reader
from .study import asdict, db, footprint, width


def pack(q, cells, states):
    number = q
    for c in cells:
        number = 3 * number + c
    size = (width(states * 3 ** len(cells)) + 7) // 8
    return number.to_bytes(size, "big")


def unpack(blob, n):
    value = int.from_bytes(blob, "big")
    cells = []
    for _ in range(n):
        value, digit = divmod(value, 3)
        cells.append(digit)
    return value, tuple(reversed(cells))


# Fixed wire schema for the 256-step study. IDs below |Q| are terminal states.
NODE = struct.Struct(">BHH")


def graph_extend(m, blob, start, group):
    """Substitute the new chunk into the old MTBDD, then canonicalize live nodes."""
    states = len(m.move)
    nodes, unique = [], {}

    def make(index, low, high):
        if low == high:
            return low
        key = index, low, high
        if key not in unique:
            unique[key] = states + len(nodes)
            nodes.append(key)
        return unique[key]

    ids = list(m.states)
    for j in reversed(range(len(group))):
        ids = [make(start + j, *(ids[q] for q in m.move[r][group[j]])) for r in m.states]
    for index, low, high in NODE.iter_unpack(blob[2:]):
        ids.append(make(index, ids[low], ids[high]))
    root = ids[int.from_bytes(blob[:2], "big")]
    live = {v: v for v in m.states}
    wire = bytearray()

    def number(v):
        if v not in live:
            index, low, high = nodes[v - states]
            a, b = number(low), number(high)
            live[v] = len(live)
            wire.extend(NODE.pack(index, a, b))
        return live[v]

    return number(root).to_bytes(2, "big") + wire


def graph_read(m, blob, mask):
    v = int.from_bytes(blob[:2], "big")
    while v >= len(m.move):
        pos = 2 + NODE.size * (v - len(m.move))
        i, low, high = NODE.unpack_from(blob, pos)
        v = high if mask[i] else low
    return v


def benchmark(samples=16):
    clock = perf_counter_ns
    start = clock()
    m = learn(3, db)
    learn_time = clock() - start
    start = clock()
    p, _ = compile_rule(m, cap=3)
    compile_time = clock() - start
    start = clock()
    inverse = reader(m, p)
    reader_time = clock() - start
    rng = random.Random(941)
    tasks = []
    for _ in range(samples):
        w = [rng.randrange(2) for _ in range(252)] + [0, 0, 2, 2]
        cut = rng.randrange(1, 236)
        mask = tuple(int(i <= cut or i >= 254) for i in range(256))
        tasks.append((tuple(w), mask, db(tuple(zip(w, mask)))))
    log = {}
    for kind in ("direct", "compiled", "diagram", "compiled_fast"):
        sizes, writes, reads = [], [], []
        for w, mask, gold in tasks:
            blob, peak = bytes(2) if kind == "diagram" else b"", 0
            start = clock()
            for i in range(0, len(w), 16):
                chunk = w[i:i + 16]
                if kind == "diagram":
                    blob = graph_extend(m, blob, i, chunk)
                elif kind == "direct":
                    blob = pack(0, unpack(blob, i)[1] + chunk, 1)
                else:
                    old = unpack(blob, i)
                    q, digits = (p.encode(chunk, old) if kind == "compiled" else batch(p, old, chunk))
                    blob = pack(q, digits, len(m.move))
                peak = max(peak, len(blob))
            writes.append(clock() - start)
            sizes.append(peak)
            start = clock()
            if kind == "diagram":
                state = graph_read(m, blob, mask)
            elif kind == "direct":
                state = m.run(zip(unpack(blob, 256)[1], mask))
            else:
                if kind == "compiled":
                    state, = p.decode(m, unpack(blob, 256), mask)
                else:
                    state = fast_read(inverse, unpack(blob, 256), mask)
            reads.append(clock() - start)
            assert m.reward[state] == gold
        log[kind] = dict(peak_bytes_max=max(sizes), peak_bytes_median=median(sizes),
                         write_job_us=median(writes)/1000, read_job_us=median(reads)/1000,
                         shared_table_bytes=footprint([m.move, m.reward] +
                                                      ([asdict(p)] if kind.startswith("compiled") else []) +
                                                      ([inverse] if kind == "compiled_fast" else [])))
    return dict(python=platform.python_version(), samples=samples,
                learn_ms=learn_time/1e6, compile_ternary_ms=compile_time/1e6, reader_ms=reader_time/1e6,
                reader_states=len(inverse[1]), methods=log)


if __name__ == "__main__":
    results = benchmark()
    Path(__file__).with_name("cost.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results)
