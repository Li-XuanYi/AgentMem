"""A reusable response to policies proposed after all literals have expired."""

from collections import defaultdict
from dataclasses import dataclass
import json
import zlib


def cost(value):
    return len(value.encode("utf8"))+2  # one tier byte, one length byte


def state(program):
    """Positive tier = newest first. Negative tier = oldest first."""
    return {p: i if recent else -i for i, (recent, keys) in enumerate(program, 1)
            for p in keys}


def load_program(data):
    if len(data) % 5:
        raise ValueError("invalid program")
    return {int.from_bytes(data[i:i+4], "big"): data[i+4]-128 for i in range(0, len(data), 5)}


def encode_program(program):
    return b"".join(p.to_bytes(4, "big")+bytes([128+t]) for p, t in state(program).items())


class Bank:
    """Streaming writer. Once a record is evicted, it is never looked up again."""

    def __init__(self, rules, budget):
        if budget < 0 or any(not 1 <= abs(t) < 127 for t in rules.values()):
            raise ValueError("invalid policy")
        self.rules, self.budget = rules, budget
        self.barrier = 128
        self.cells = []
        self.used = 0

    def put(self, path, value):
        t = self.rules.get(path, 127)
        priority = abs(t)
        if priority > self.barrier or (priority == self.barrier and t < 0):
            return
        i = 0
        for j, (p, x) in enumerate(self.cells):
            if x == value:
                if p < priority or (p == priority and t < 0):
                    return
                self.cells.pop(j)
                self.used -= cost(value)
                break
        while i < len(self.cells) and (self.cells[i][0] < priority or
                                      (self.cells[i][0] == priority and t < 0)):
            i += 1
        self.cells.insert(i, (priority, value))
        self.used += cost(value)
        while self.used > self.budget:
            self.barrier, old = self.cells.pop()
            self.used -= cost(old)

    def dump(self):
        return bytes([self.barrier])+b"".join(bytes([p, cost(x)-2])+x.encode("utf8") for p, x in self.cells)

    @classmethod
    def restore(cls, rules, budget, data):
        result = cls(rules, budget)
        result.barrier = data[0]
        i = 1
        while i < len(data):
            tier, width = data[i:i+2]
            i += 2
            result.cells.append((tier, data[i:i+width].decode("utf8")))
            i += width
        if i != len(data) or i-1 > budget:
            raise ValueError("corrupt checkpoint")
        result.used = i-1
        return result


def compact(x):
    return zlib.compress(json.dumps(x, separators=(",", ":")).encode(), 9)


@dataclass(frozen=True)
class Boundary:
    # One row per possible earliest or latest winning occurrence of this target.
    options: tuple
    size: int


@dataclass(frozen=True)
class Receipt:
    # Active sources in this episode, indexed locally for bitmask arithmetic.
    paths: tuple
    targets: tuple
    slots: tuple

    def packet(self):
        """Encode sparse signatures once per distinct histogram."""
        buf = bytearray()

        def put(k):
            while k >= 128:
                buf.append(128 | k & 127)
                k >>= 7
            buf.append(k)

        def mask(k):
            put(k.bit_count())
            while k:
                x = k & -k
                put(x.bit_length()-1)
                k ^= x

        put(len(self.paths))
        for path in self.paths:
            buf.extend(path.to_bytes(4, "big"))
        put(len(self.slots))
        for (key, leaf), label in self.slots:
            buf.extend(key.to_bytes(4, "big")+leaf.to_bytes(4, "big"))
            put(label)
        put(len(self.targets))
        # Targets can have many overlapping blockers. Intern repeated histograms.
        known = {}
        for y in self.targets:
            put(y.size)
            put(len(y.options))
            for p, _, blocks in y.options:
                put(p)
                if blocks in known:
                    put(known[blocks]+1)
                    continue
                known[blocks] = len(known)
                put(0)
                put(len(blocks))
                for _, left, right, n, mass in blocks:
                    mask(left)
                    mask(right)
                    put(n)
                    put(mass)
        return zlib.compress(bytes(buf), 9)

    @classmethod
    def unpack(cls, data):
        buf = iter(zlib.decompress(data))

        def get():
            i = k = 0
            while True:
                b = next(buf)
                k |= (b & 127) << i
                if b < 128:
                    return k
                i += 7

        def integer():
            return int.from_bytes(bytes(next(buf) for _ in range(4)), "big")

        def mask():
            return sum(1 << get() for _ in range(get()))

        paths = tuple(integer() for _ in range(get()))
        slots = tuple(((integer(), integer()), get()) for _ in range(get()))
        targets, known = [], []
        for _ in range(get()):
            size, opts = get(), []
            for tick in range(get()):
                p, ref = get(), get()
                if ref:
                    blocks = known[ref-1]
                else:
                    new = []
                    for _ in range(get()):
                        left, right = mask(), mask()
                        new.append((left | right, left, right, get(), get()))
                    blocks = tuple(new)
                    known.append(blocks)
                opts.append((p, tick, blocks))
            targets.append(Boundary(tuple(opts), size))
        if next(buf, None) is not None:
            raise ValueError("extra bytes")
        return cls(paths, tuple(targets), slots)

    def resolve(self, rules, depth=None, diagnostics=None):
        groups = {}
        for i, p in enumerate(self.paths):
            t = rules.get(p, 127)
            groups[t] = groups.get(t, 0) | (1 << i)
        rank = {}
        better = 0
        for t in sorted(groups, key=abs):
            mask = groups[t]
            # Each source maps to a tier, all members use the same order.
            rank[t] = better, mask
            better |= mask
        result = []
        for y in self.targets:
            choice = None
            for p, time, blocks in y.options:
                t = rules.get(self.paths[p], 127)
                key = (abs(t), -time if t > 0 else time)
                if choice is None or key < choice[0]:
                    choice = key, t, blocks
            _, t, blocks = choice
            better, same = rank[t]
            width, local = y.size, 0
            for all_paths, left, right, n, mass in blocks:
                high = all_paths & better
                peer = (right if t > 0 else left) & same
                if depth is None and diagnostics is None:
                    if high:
                        width += mass
                    elif peer:
                        width += mass
                        local += n
                    continue
                # Union of all earlier records, minus the higher tiers alone.
                # A default-tier target can start with the observed unedited
                # recency cut, so only its older blockers need extras.
                h = high.bit_count()
                ahead = (h + peer.bit_count()) if t != 127 or not right else 1
                if diagnostics is not None:
                    diagnostics[max(h, ahead)] += 1
                before = 1 if t == 127 and right else union_term(ahead, depth)
                width += mass*before
                local += n*(before-union_term(h, depth))
            result.append((width, abs(t), local))
        return tuple(result)


def union_term(owners, depth):
    if depth is None or depth >= owners:
        return int(owners > 0)
    from math import comb
    return 1-(-1)**depth*comb(owners-1, depth)


def issue(stream, demand):
    """Training only. Discard values, transcripts and the original order at return."""
    paths = tuple(sorted({p for p, _ in stream}))
    indices = {p: i for i, p in enumerate(paths)}
    seen = defaultdict(lambda: defaultdict(list))
    for t, (p, v) in enumerate(stream):
        seen[v][indices[p]].append(t)
    values = tuple(dict.fromkeys(v for _, v in demand))
    targets = []
    for y in values:
        candidates = sorted((t, p) for p, ids in seen[y].items() for t in {ids[0], ids[-1]})
        options = []
        for tick, (t, p) in enumerate(candidates):
            hist = defaultdict(lambda: [0, 0])
            for v, rows in seen.items():
                if y == v:
                    continue
                left = right = 0
                for j, ids in rows.items():
                    if ids[0] < t:
                        left |= 1 << j
                    if ids[-1] > t:
                        right |= 1 << j
                group = hist[left | right, left, right]
                group[0] += 1
                group[1] += cost(v)
            options.append((p, tick, tuple((*k, *a) for k, a in sorted(hist.items()))))
        targets.append(Boundary(tuple(options), cost(y)))
    return Receipt(paths, tuple(targets), tuple((field, values.index(y)) for field, y in demand))
