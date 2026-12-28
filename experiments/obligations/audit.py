"""Independent audits of the published witnesses. Requires only standard Python."""
from itertools import combinations
from hashlib import sha256
import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys

from . import expert, game, reference
from .core import Oracle, indices
from .deploy import SEND, writer_step

BASE = Path(__file__).parent
RESULTS = BASE / "results"


def isolated(program, paths):
    """One isolated interpreter per cut. No prefix policy, episode ID or old reply."""
    roots, table = bytes.fromhex(program["roots"]), bytes.fromhex(program["worker"])
    assert sha256(roots + table).hexdigest() == program["scores"]["worker_sha256"]
    writer = bytes.fromhex(program["writer"])
    assert len(roots) <= 16
    # The worker receives only the common program and bytes on stdin. A byte
    # 8..15 restarts it at the designated message. Subsequent bytes are 0..2.
    worker = """
import sys
from struct import unpack_from
f = sys.stdin.buffer
size = int.from_bytes(f.read(2), "little")
roots = f.read(size)
nodes = f.read(int.from_bytes(f.read(4), "little"))
while data := f.read(1):
    c = data[0]
    if c >= 8:
        p, = unpack_from("<H", roots, 2*(c-8))
    else:
        p = row[1+c]
    row = unpack_from("<BHHH", nodes, 7*p)
    sys.stdout.buffer.write(bytes((row[0],)))
    sys.stdout.buffer.flush()
"""
    successes = 0
    with Popen([sys.executable, "-I", "-S", "-B", "-c", worker], stdin=PIPE, stdout=PIPE) as proc:
        try:
            proc.stdin.write(len(roots).to_bytes(2, "little") + roots +
                             len(table).to_bytes(4, "little") + table)
            for safe, (moves, h) in zip(game.SAFE, paths, strict=True):
                pointer, opened = None, set()
                for expected in moves[:7]:
                    row = writer_step(writer, pointer)
                    a = row[0]
                    assert a == expected
                    if a not in safe:
                        break
                    pointer = row[1 + safe[a]]
                    opened.add(a)
                if len(opened) != 7:
                    continue
                message = pointer - SEND
                assert 0 <= message < 8
                c = 8 + message
                for _ in range(7):
                    proc.stdin.write(bytes((c,)))
                    proc.stdin.flush()
                    a, = proc.stdout.read(1)
                    if a not in safe:
                        break
                    opened.add(a)
                    c = safe[a]
                assert (len(opened) == 14) == (len(h) == 14)
                successes += len(opened) == 14
        finally:
            proc.stdin.close()
        assert proc.wait(timeout=10) == 0
    assert successes == program["scores"]["success"]
    return successes


def inspect_three():
    """All 1..3-group partitions at cut 3 of the post hoc planner, modulo colors."""
    rows, _, _, _, blocks = game.cut(expert.baseline()[1], 3)
    assert len(blocks) == 12
    oracle = Oracle(rows)
    pairs = set()
    for i, j in combinations(range(len(blocks)), 2):
        mask = blocks[i] | blocks[j]
        if not reference.feasible(tuple(rows[q] for q in indices(mask))):
            pairs.add((i, j))

    def visit(i, groups):
        if i < len(blocks):
            for j, group in enumerate(groups):
                if not any((t, i) in pairs for t in group):
                    yield from visit(i+1, groups[:j] + (group+(i,),) + groups[j+1:])
            if len(groups) < 3:
                yield from visit(i+1, groups+((i,),))
            return
        yield tuple(sum(blocks[x] for x in g) for g in groups)

    counts = [0, 0, 0]
    checked = {}
    for bins in visit(0, ()):
        counts[0] += 1
        if not all(oracle.possible(g, "next") for g in bins):
            continue
        counts[1] += 1
        for g in bins:
            if g not in checked:
                checked[g] = reference.feasible(tuple(rows[t] for t in indices(g)))
                assert checked[g] == oracle.possible(g)
        counts[2] += all(checked[g] for g in bins)
    assert counts[1] and counts[2] == 0
    return counts


if __name__ == "__main__":
    machines = json.loads((RESULTS / "machines.json").read_text("utf8"))
    for label, planner in (("registered", game.baseline), ("optimum", expert.baseline)):
        print(label, isolated(machines[label], planner()[1]))
    print("pair-compatible, also common first, also feasible:", inspect_three())
