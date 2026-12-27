"""Induce rival source paths from text and observed actions. No benchmark imports."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def words(text):
    return tuple(token.strip(".,:;!?") for token in text.split())


def shape(row):
    return row[0], len(row)


@dataclass(frozen=True, order=True)
class Source:
    signature: tuple
    key: int
    start: int
    stop: int

    def read(self, row):
        if shape(row) == self.signature:
            return row[self.key], " ".join(row[self.start:self.stop])
        return None


@dataclass(frozen=True, order=True)
class Binding:
    question: tuple
    key: int
    tool: str
    field: str
    first: Source
    second: Source

    def record(self):
        return asdict(self)


def candidates(history, query, tool, field, value, varying):
    """Enumerate rival spans using a shared query token and a varying argument.

    A matching span on one side anchors its counterpart by length. Multiple
    episodes must agree on the positions, even on failed attempts.
    """
    answer = words(value)
    if not answer or not all(answer):
        return
    for left, right in combinations(history, 2):
        if shape(left) == shape(right):
            continue
        for j, k in enumerate(query):
            if not varying(query, j) or k not in left or k not in right:
                continue
            # Recurring literals may also join. The caller checks key variation.
            for l in (p for p, token in enumerate(left) if k == token):
                for r in (p for p, token in enumerate(right) if k == token):
                    width = len(answer)
                    if not any(answer == row[i:i+width] for row in (left, right)
                               for i in range(len(row)-width+1)):
                        continue
                    for i in range(len(left)-width+1):
                        a = left[i:i+width]
                        if k in a or any(t in query for t in a):
                            continue
                        for h in range(len(right)-width+1):
                            b = right[h:h+width]
                            if a == b or answer not in (a, b) or k in b:
                                continue
                            yield Binding(shape(query), j, tool, field,
                                          Source(shape(left), l, i, i+width),
                                          Source(shape(right), r, h, h+width)), int(answer == b)


def propose(probes):
    """Batch discovery only. Outcome and gold are deliberately absent."""
    # Drop fixed literals before forming the Cartesian product of source spans.
    templates = {}
    for history, query, _ in probes:
        for text in (*history, query):
            row = words(text)
            sig = shape(row)
            if sig not in templates:
                templates[sig] = list(row)
            for i, value in enumerate(row):
                if templates[sig][i] != value:
                    templates[sig][i] = None

    def varying(row, i):
        return templates[shape(row)][i] is None

    support = Counter()
    for history, query, calls in probes:
        past, ask = list(map(words, history)), words(query)
        votes = set()
        for tool, field, value in calls:
            for rule, side in candidates(past, ask, tool, field, value, varying):
                if any(not all(templates[src.signature][i] is None for i in
                               [src.key, *range(src.start, src.stop)])
                       for src in (rule.first, rule.second)):
                    continue
                votes.add((rule, side))
        support.update(votes)
    options = {rule for rule, _ in support if support[rule, 0] and support[rule, 1]}
    if not options:
        raise ValueError("no rival paths with two-sided evidence")
    ranked = sorted(options, key=lambda p: (-(support[p, 0]+support[p, 1]),
                                            -min(support[p, 0], support[p, 1]), p))
    top = ranked[0]
    return top, [support[top, i] for i in (0, 1)], len(ranked)


class Memory:
    """Each accepted source emits its own keyed overwrite rule."""

    def __init__(self, program, mode):
        self.program, self.mode = program, mode
        self.cells = {}
        self.peak = 0

    def step(self, text):
        row = words(text)
        p = self.program
        if shape(row) == p.question:
            return self.cells.get("*" if self.mode == "global" else row[p.key])
        for side, source in enumerate((p.first, p.second)):
            match = source.read(row)
            if match is None:
                continue
            k, v = match
            if self.mode == "global":
                self.cells["*"] = v
            elif self.mode == "latest" or self.mode == side:
                self.cells[k] = v
            elif self.mode == "first":
                self.cells.setdefault(k, v)
            self.peak = max(self.peak, len(pack(self.cells)))
        return None


def mark(program, history, query, calls):
    """Only the orientation survives. Discard ambiguous and unsupported calls."""
    rival = []
    for side in (0, 1):
        mem = Memory(program, side)
        for text in history:
            mem.step(text)
        rival.append(mem.step(query))
    vals = {v for tool, field, v in calls if (tool, field) == (program.tool, program.field)}
    if None in rival or rival[0] == rival[1] or len(vals) != 1:
        return None
    value, = vals
    return rival.index(value) if value in rival else None
