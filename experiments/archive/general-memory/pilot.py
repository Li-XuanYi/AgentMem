"""Finite, deterministic checks of the staged read model. Python 3.10+."""
from itertools import product
import json
import random
import sqlite3


def addresses(q, depth):
    return product(range(q), repeat=depth)


def packet_key(path, j, early):
    return (() if early else tuple(a // 2 for a in path), j)


def encode(records, early):
    # No path choice or requested column is an input to the writer.
    state = {}
    for (path, j), value in records.items():
        key = packet_key(path, j, early)
        state[key] = state.get(key, 0) ^ value
    return state


class Unavailable(Exception):
    pass


class Window:
    """The source enforces the window. Only an exact item read is exposed."""
    def __init__(self, q, depth, prefix, digit, fetch):
        self.prefix, self.digit, self.fetch = prefix, digit, fetch
        self.q, self.depth = q, depth
        self.limit = (q - 1) * q ** (depth - len(prefix) - 1)
        self.reads = 0
        self.closed = False

    def read(self, path, j):
        level = len(self.prefix)
        if (self.closed or len(path) != self.depth or path[:level] != self.prefix
                or path[level] == self.digit or self.reads >= self.limit):
            raise AssertionError("out-of-contract read")
        self.reads += 1
        version, value = self.fetch(path, j)
        if version != 1:
            raise Unavailable("wrong version")
        return value


def advance(state, w, column=None):
    # Only the current digest, public prefix, current branch and window are visible.
    q, a = w.q, w.digit
    suffix_depth = w.depth - len(w.prefix) - 1
    early = column is not None
    if early:
        out = {((), column): state[(), column]}
        peers, cols = [i for i in range(q) if i != a], (column,)
    else:
        out = {(p[1:], j): v for (p, j), v in state.items() if p[0] == a // 2}
        peers, cols = [a ^ 1], range(q - 1)
    for other in peers:
        for tail in addresses(q, suffix_depth):
            for j in cols:
                out[packet_key(tail, j, early)] ^= w.read(w.prefix + (other,) + tail, j)
    assert w.reads == w.limit
    w.closed = True
    return out


def replay(initial, q, path, fetch, column=None):
    # The harness reveals one digit to the policy at a time.
    state, total = initial, 0
    for level, digit in enumerate(path):
        w = Window(q, len(path), path[:level], digit, fetch)
        state = advance(state, w, column)
        total += w.reads
    assert total == q ** len(path) - 1
    return {j: v for (p, j), v in state.items() if not p}


def verify_dataset(q, depth, data, fetch):
    assert q % 2 == 0 and q >= 2
    initial = [encode(data, early) for early in (False, True)]
    assert [len(x) for x in initial] == [(q - 1) * (q // 2) ** depth, q - 1]
    checks = 0
    for p in addresses(q, depth):
        late = replay(initial[0], q, p, fetch)
        for j in range(q - 1):
            early = replay(initial[1], q, p, fetch, j)
            assert early[j] == data[p, j] == late[j]
            checks += 1
    return checks


def exhaustive():
    # Every input for 4 leaves x 3 one-bit columns; every path and query.
    cells = list(product(addresses(4, 1), range(3)))
    checks = 0
    for mask in range(1 << len(cells)):
        data = {addr: (mask >> i) & 1 for i, addr in enumerate(cells)}
        checks += verify_dataset(4, 1, data, lambda p, j: (1, data[p, j]))
    return checks


def sql_run(q, depth, label, seed):
    # Synthetic payloads, genuine SQL operations. No model or external service.
    rng = random.Random(seed)
    fields = {"calendar": ["time", "venue", "equipment"],
              "dataset": ["unit", "filter", "owner"]}[label]
    data = {}
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table items(path text, col int, v int, value blob, primary key(path,col))")
        for p in addresses(q, depth):
            for j, field in enumerate(fields):
                raw = (label + "/" + field + "/" + str(rng.getrandbits(48))).encode().ljust(40)
                assert len(raw) == 40
                data[p, j] = int.from_bytes(raw, "big")
                db.execute("insert into items values(?,?,1,?)", (str(p), j, raw))

        def fetch(p, j):
            ver, raw = db.execute("select v,value from items where path=? and col=?",
                                  (str(p), j)).fetchone()
            return ver, int.from_bytes(raw, "big")

        checks = verify_dataset(q, depth, data, fetch)
        state = encode(data, False)
        rejected = 0
        for level in range(depth):
            p = (0,) * level + (1,) + (0,) * (depth - level - 1)
            db.execute("update items set v=2, value=zeroblob(40) where path=? and col=0", (str(p),))
            try:
                replay(state, q, (0,) * depth, fetch)
            except Unavailable:
                rejected += 1
            db.execute("update items set v=1, value=? where path=? and col=0",
                       (data[p, 0].to_bytes(40, "big"), str(p)))
        assert rejected == depth
        return {"scope": label, "levels": depth, "paired_checks": checks,
                "early_slots": q - 1, "late_slots": len(state), "full_slots": len(data),
                "reads_per_path_per_policy": q ** depth - 1, "version_rejections": rejected}
    finally:
        db.close()


def denial_test():
    data = {addr: 0 for addr in product(addresses(4, 2), range(3))}
    p, j = (0, 0), 1
    other = dict(data)
    other[p, j] = other[(1, 0), j] = 1
    # If the first read window is skipped, later observations cannot separate these histories.
    assert encode(data, False) == encode(other, False)
    assert all(data[k] == other[k] for k in data if k[0][0] == 0 and k[0][1] != 0)
    assert data[p, j] != other[p, j]
    w = Window(4, 2, (), 0, lambda addr, col: (1, data[addr, col]))
    rejects = 0
    for addr in [(0, 1), (1, 1)]:
        try:
            w.read(addr, 0)
        except AssertionError:
            rejects += 1
        w.closed = True
    assert rejects == 2
    return {"missing_window_collision": True, "illegal_reads_blocked": rejects}


if __name__ == "__main__":
    assert __debug__, "Do not run with -O"
    print(json.dumps({"one_level_all_binary_inputs": exhaustive(),
                      "sqlite": [sql_run(4, h, name, h * 7 + i)
                                 for h in (2, 3, 4)
                                 for i, name in enumerate(("calendar", "dataset"))],
                      "controls": denial_test()}, indent=2))
