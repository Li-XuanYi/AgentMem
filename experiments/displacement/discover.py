"""Build a deferred tool call and mutations from successful single-call trials."""

from collections import Counter, defaultdict
from dataclasses import dataclass, astuple
import json
import re
import zlib


def tokens(text):
    return tuple(x.strip(".,!?;:") for x in text.split())


def shape(row):
    return row[0], len(row)


def style(s):
    # Preserve punctuation, replacing alphabetic and numeric stretches.
    return re.sub(r"[a-zA-Z]+", "w", re.sub(r"[0-9]+", "#", str(s)))


def expression(x, args):
    i, pos, width, prefix, suffix, number = x
    middle = "" if i < 0 else " ".join(args[i][pos:pos+width])
    result = prefix+middle+suffix
    return int(result) if number else result


def fit(rows, name):
    # Strings are one copied span with a fixed left and right affix.
    proposals = set()
    for args, target in rows:
        y = str(target[name])
        number = isinstance(target[name], int)
        proposals.add((-1, 0, 0, y, "", number))
        for i, t in enumerate(args):
            for j in range(len(t)):
                for width in range(1, min(5, len(t)-j)+1):
                    part = " ".join(t[j:j+width])
                    if part and part in y:
                        a, _, b = y.partition(part)
                        if not number or not (a or b):
                            proposals.add((i, j, width, a, b, number))

    def rank(x):
        i, j, width, pre, post, _ = x
        try:
            hits = sum(expression(x, args) == target[name] for args, target in rows)
        except ValueError:
            hits = -1
        return (-hits, int(i > 0), len(pre)+len(post), -i, width, j, x)
    return min(proposals, key=rank)


def mutations(rows, fields, key):
    """Search a different same-shaped value in a linked historical message."""
    best = None
    for name, expr in fields:
        i, pos, width, _, _, _ = expr
        if i <= 0:
            continue
        for k in range(1, len(rows[0][0])):
            if k == i:
                continue
            for j in range(len(rows[0][0][k])-width+1):
                alt = (k, j, *expr[2:])
                same = set()
                for args, _ in rows:
                    try:
                        original, other = expression(expr, args), expression(alt, args)
                    except ValueError:
                        same.clear()
                        break
                    if str(other) == args[0][key]:
                        same.clear()
                        break
                    if other != original and style(original) == style(other):
                        same.add(other)
                if len(same) >= 3:
                    candidate = (-len(same), name, alt)
                    if best is None or candidate < best:
                        best = candidate
    return best[1:] if best else None


@dataclass
class Program:
    request: tuple
    key: int
    sources: list
    tool: str
    fields: list
    alternate: tuple
    test: list
    pattern: list

    def pack(self):
        return zlib.compress(json.dumps(astuple(self), separators=(",", ":")).encode(), 9)

    @classmethod
    def unpack(cls, data):
        out = cls(*json.loads(zlib.decompress(data)))
        out.request = tuple(out.request)
        out.sources = [(tuple(sig), pos) for sig, pos in out.sources]
        return out

    def call(self, args, rival=False):
        name, alt = self.alternate
        return self.tool, {k: expression(alt if rival and k == name else rule, args)
                           for k, rule in self.fields}


def infer(samples):
    """samples are (prior user messages, current text, winning tool, arguments).

    Only admit a relation if a varying token joins every instance. A second
    historical source is needed for a same-key falsification experiment.
    """
    groups = defaultdict(list)
    for history, query, tool, args in samples:
        row = tokens(query)
        if not args or not all(type(v) in (str, int) for v in args.values()):
            continue
        groups[shape(row), tool, tuple(sorted(args))].append(
            ([tokens(s) for s in history], row, args))
    programs = []
    for (query, tool, names), jobs in groups.items():
        if len(jobs) < 4:
            continue
        for key in range(query[1]):
            if len({q[key] for _, q, _ in jobs}) < 3:
                continue
            links = Counter()
            for history, row, _ in jobs:
                links.update({(shape(t), j) for t in history
                              for j, v in enumerate(t) if v == row[key]})
            matches = {}
            for (sig, where), support in sorted(links.items()):
                if support == len(jobs):
                    matches.setdefault(sig, where)
            if len(matches) < 2:
                continue
            # Order source types by their first observed occurrence.
            indices = {}
            for j, t in enumerate(jobs[0][0]):
                indices.setdefault(shape(t), j)
            src = sorted(matches.items(), key=lambda x: indices[x[0]])
            rows = []
            for history, row, args in jobs:
                chosen = [next(t for t in reversed(history)
                               if shape(t) == sig and t[j] == row[key]) for sig, j in src]
                rows.append(([row]+chosen, args))
            fields = [(k, fit(rows, k)) for k in names]
            alt = mutations(rows, fields, key)
            if not alt:
                continue
            pattern = [col[0] if len(set(col)) == 1 else None
                       for col in zip(*(q for _, q, _ in jobs), strict=True)]
            prog = Program(query, key, src, tool, fields, alt, [], pattern)
            programs.append((prog, rows))
    return programs


class Bank:
    """Online extraction. No API for retaining the history or querying the world."""

    def __init__(self, program, budget=512, *, rival=False, global_key=False, compact=False):
        self.code = program.pack()
        self.size = len(self.code)+2
        self.p = Program.unpack(self.code)
        self.cells = {}
        self.peak = self.size+2
        self.compact = compact
        self.global_key = global_key
        self.rival = rival
        self.cap = budget
        self.evicted = 0

    def checkpoint(self):
        # Keys include a learned source number. Dict order is insertion order.
        def dump():
            return json.dumps(self.cells, separators=(",", ":"), ensure_ascii=False).encode()
        if self.compact:
            # The immutable program also supplies the field order for each source.
            # Store their values in order, and compress the whole checkpoint.
            def dump():
                return zlib.compress(json.dumps(self.cells, separators=(",", ":"),
                                                ensure_ascii=False).encode(), 9)
        packet = dump()
        while self.size+len(packet) > self.cap:
            if not self.cells:
                raise ValueError("program alone exceeds budget")
            del self.cells[next(iter(self.cells))]
            self.evicted += 1
            packet = dump()
        self.peak = max(self.peak, self.size+len(packet))
        self.cells = json.loads(zlib.decompress(packet) if self.compact else packet)
        self.p = Program.unpack(self.code)

    def step(self, text, job=0):
        row = tokens(text)
        p = self.p
        name, alt = p.alternate
        exprs = [(k, alt if self.rival and k == name else rule) for k, rule in p.fields]

        def slot(i, key):
            return str(job)+"/"+str(i)+"/"+("*" if self.global_key else key)

        result = None
        for i, (sig, j) in enumerate(p.sources, 1):
            if shape(row) != sig:
                continue
            writes = {k: expression(rule, {i: row}) for k, rule in exprs if rule[0] == i}
            if writes:
                addr = slot(i, row[j])
                self.cells.pop(addr, None)
                self.cells[addr] = list(writes.values()) if self.compact else writes
        if shape(row) == p.request and all(
                fixed is None or fixed == word for fixed, word in zip(p.pattern, row)):
            target = row[p.key]
            values = {}
            for key, rule in exprs:
                if rule[0] <= 0:
                    values[key] = expression(rule, {0: row})
                else:
                    cell = self.cells.get(slot(rule[0], target), {})
                    if self.compact and cell:
                        fields = [k for k, r in exprs if r[0] == rule[0]]
                        cell = dict(zip(fields, cell, strict=True))
                    if key in cell:
                        values[key] = cell[key]
            if len(values) == len(exprs):
                result = p.tool, values
        self.checkpoint()
        return result
