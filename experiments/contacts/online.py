"""Measure the interleaved comparison automaton on the same confirmation blocks."""
from itertools import product
import random

from .assets import ROOT, REPORTS, put, read, verify
from .faults import corrupt
from .freeze import training
from .paths import parse_training, paths
from .ports import ANCHOR, decode, match, permitted, signature


def advance(packed, key, failure, keys):
    """One 3-bit field per rule. A passing comparison also clears a chain boundary."""
    sink = keys+2
    if sink > 7:
        raise ValueError("need larger fields")
    result = 0
    for j, bad in enumerate(failure):
        code = (packed >> (3*j)) & 7
        if code == sink:
            nxt = sink
        elif bad and code != 2+key:
            nxt = sink if code else 2+key
        elif code == 2+key:
            nxt = 1
        else:
            nxt = code
        result |= nxt << (3*j)
    return result


def interleaved(episodes, names, widths):
    """Keep one previous address record per key. No path or contact log."""
    keys = len(names)
    programs = tuple(product(*(range(k) for k in widths)))
    storage = (len(programs)*3+7)//8
    data = bytes(storage)
    for story in episodes:
        pending = {}
        for event in story:
            if event is None:
                continue
            x, args, t, active = event
            key = names.index(x)
            if key in pending:
                u, old = pending.pop(key)
                edge = (u, 2*t if t != ANCHOR else ANCHOR, match(old, args))
                failure = (not permitted(edge, program) for program in programs)
                data = advance(int.from_bytes(data, "little"), key, failure, keys).to_bytes(storage, "little")
            if active:
                pending[key] = 2*t+1 if t != ANCHOR else ANCHOR, args
            else:
                data = advance(int.from_bytes(data, "little"), key, [0]*len(programs), keys).to_bytes(storage, "little")
        for key in range(keys):
            data = advance(int.from_bytes(data, "little"), key, [0]*len(programs), keys).to_bytes(storage, "little")
    bits = int.from_bytes(data, "little")
    return {w for i, w in enumerate(programs) if ((bits >> (3*i)) & 7) != keys+2}, storage


def positions(episodes):
    """Evaluator-only fault injection. Match the grouped path order exactly."""
    for i, story in enumerate(episodes):
        pending = {}
        for j, event in enumerate(story):
            if event is None:
                continue
            x, _, _, active = event
            seq = pending.pop(x, [])+[(i, j)]
            if active:
                pending[x] = seq
            elif len(seq) > 1:
                yield seq
        for seq in pending.values():
            if len(seq) > 1:
                yield seq


def matched_worlds():
    """Identical action multiset, contact gap and endpoints. Only the update timing changes."""
    from .learn import contacts
    a, b, x, y, z = "a", "b", "x", "y", "z"
    base = (1, 0, a, y)
    first, second = (0, 1, a, x), (0, 2, a, x)
    other, move = (1, 0, b, y), (1, 0, a, z)
    worlds = [[base, other, first, move, second], [base, move, first, other, second]]
    assert sorted(worlds[0]) == sorted(worlds[1])
    rows = list(contacts(worlds, [a, b], 0))
    assert len({(r.gap, r.a, r.b, r.current) for r in rows}) == 1
    valid = [[k for k in ("live", "snap") if r.b in r.compatible(k)] for r in rows]
    assert valid == [["live"], ["live", "snap"]]
    return valid


def main():
    verify()
    lex, side, policies, _, _ = training()
    inputs = [r["input"] for r in read(ROOT/"train5.json")]
    past = set(inputs[:4000])
    remaining = [s for s in inputs[4000:] if s not in past]
    templates, episodes, _ = parse_training(remaining[:992], lex, side, policies["contact"])
    width = (2,)*(2*len(templates))
    compared = 0
    for i in range(124):
        block = episodes[8*i:8*i+8]
        where = list(positions(block))
        records = list(paths(block))
        assert [len(p)-1 for p in where] == list(map(len, records))
        choices = [(j, k) for j, p in enumerate(records) for k in range(len(p)-1)]
        j, k = random.Random(560000+i).choice(choices)
        u, v = where[j][k+1]
        modified = [list(row) for row in block]
        x, args, t, active = modified[u][v]
        modified[u][v] = x, args[::-1], t, active
        swapped = records[:j]+[corrupt(records[j], k)]+records[j+1:]
        assert list(paths(modified)) == swapped
        for stream, groups in ((block, records), (modified, swapped)):
            got, storage = interleaved(stream, lex.sides[side], width)
            reference = decode(width, signature(width, groups), "event")
            assert reference == got
            compared += 1
    report = dict(programs=2**len(width), state_bytes=storage, checks=compared,
                  equal=compared, matched=matched_worlds())
    print(report)
    put(REPORTS/"online.json", report)


if __name__ == "__main__":
    main()
