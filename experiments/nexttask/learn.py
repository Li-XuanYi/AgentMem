"""Synthesize an event monitor and its delayed audit from unlinked counts.

An event is a symbolic receipt. The terminal decision either keeps the first
attempt or selects an independently prepared second one. No unchosen label
is passed to the learner.
"""

from collections import Counter
from dataclasses import dataclass, field
import json
from math import sqrt
import zlib


def size(obj):
    return len(zlib.compress(json.dumps(obj, separators=(",", ":")).encode(), 9))


def motifs(events):
    """All contiguous words strictly before the last receipt, one hit per task."""
    return {events[i:j] for j in range(1, len(events)) for i in range(j)}


def frechet(n, x, y):
    if not (0 <= min(x, y) <= max(x, y) <= n):
        raise ValueError("inconsistent marginal")
    return max(0, x+y-n), min(x, y)


def interval(total, early, late):
    """Sharp signed sum over one rectangle given *only* these marginal counts.

    Every input is a pair (#positive, #negative) of randomized advantage signs.
    Other recorded words can further constrain which tables are realizable.
    """
    p, m = [frechet(*col) for col in zip(total, early, late, strict=True)]
    return p[0]-m[1], p[1]-m[0]


def reverse(pair):
    return -pair[1], -pair[0]


def contrast(action, reward):
    if action not in (0, 1) or reward not in (0, 1):
        raise ValueError("one binary draw and one terminal bit required")
    return int(2*action-1)*int(2*reward-1)


def net(pair):
    return pair[0]-pair[1]


def enough(pair):
    return net(pair) > sqrt(sum(pair))


def record(table, key, sign):
    table.setdefault(key, [0, 0])[int(sign < 0)] += 1


@dataclass
class Margins:
    total: list = field(default_factory=lambda: [0, 0])
    history: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)

    def observe(self, events, action, reward):
        sign = contrast(action, reward)
        self.total[int(sign < 0)] += 1
        record(self.last, events[-1], sign)
        for pattern in motifs(events):
            record(self.history, pattern, sign)

    def packet(self):
        return [self.total, sorted(self.history.items()), sorted(self.last.items())]

    @classmethod
    def restore(cls, packet):
        total, words, tail = json.loads(json.dumps(packet))
        return cls(total, {tuple(w): n for w, n in words}, dict(tail))


@dataclass(frozen=True)
class Probe:
    tail: str
    word: tuple
    present: bool
    low: int
    high: int

    def test(self, events):
        return self.tail == events[-1] and contains(events[:-1], self.word) == self.present


def propose(archive, *, direct=False):
    """One candidate flip per tail. No identifiers or links to the training tasks."""
    total = archive.total
    n = sum(total)
    out = {}
    for tail, right in archive.last.items():
        if sum(right) < 3:
            continue
        base = enough(right)
        best = None
        for w, count in archive.history.items():
            if min(sum(count), n-sum(count)) < 3:
                continue
            for yes in (True, False):
                left = count if yes else [s-v for s, v in zip(total, count)]
                bounds = interval(total, left, right)
                lo, hi = reverse(bounds) if base else bounds
                # A flip that could not have helped does not request new storage.
                if hi <= 0 and not direct:
                    continue
                polarity = -1 if base else 1
                marginal = polarity*(net(left)-sum(left)*net(total)/n)/sqrt(sum(left))
                # Prefer the largest guaranteed gain. For unresolved signs use
                # the marginal contrast, then the amount at stake.
                key = (marginal,) if direct else (max(lo, 0), marginal, hi, hi-lo)
                order = (*key, -len(w), w, yes)
                if best is None or order > best:
                    best = order
                    out[tail] = Probe(tail, w, yes, *bounds)
    return out


def contains(events, word):
    return any(events[i:i+len(word)] == word for i in range(len(events)-len(word)+1))


class Machine:
    """Compile selected tests to a shared prefix automaton with sticky hit bits.

    The previous event is buffered for one step to keep it out of its own past.
    The wire program consists of pattern strings, generated tests and defaults.
    """
    def __init__(self, defaults, rules):
        self.defaults = set(defaults)
        self.rules = rules
        words = sorted({word for word, _ in rules.values()})
        self.index = {word: i for i, word in enumerate(words)}
        self.states = sorted({()} | {w[:i] for w in words for i in range(1, len(w)+1)})
        by_state = {q: j for j, q in enumerate(self.states)}
        self.edges = {}
        self.outputs = []
        alphabet = {x for w in words for x in w}
        for j, q in enumerate(self.states):
            self.outputs.append(sum(1 << i for w, i in self.index.items() if q[-len(w):] == w))
            for token in alphabet:
                row = q+(token,)
                self.edges[j, token] = next(by_state[row[i:]] for i in range(len(row)+1)
                                            if row[i:] in by_state)

    def packet(self):
        return [sorted(self.defaults), sorted(self.rules.items())]

    @classmethod
    def restore(cls, packet):
        default, rules = json.loads(json.dumps(packet))
        return cls(default, {tail: (tuple(w), yes) for tail, (w, yes) in rules})

    def advance(self, packet, token):
        state, hits, prev = packet
        if prev is not None:
            state = self.edges.get((state, prev), 0)
            hits |= self.outputs[state]
        return state, hits, token

    def run(self, events):
        packet = (0, 0, None)
        for token in events:
            packet = self.advance(packet, token)
        return self.finish(packet)

    def finish(self, packet):
        _, hits, prev = packet
        result = prev in self.defaults
        if prev in self.rules:
            word, present = self.rules[prev]
            if bool(hits & (1 << self.index[word])) == present:
                result = not result
        return int(result)


def fit(archive, confirm, *, direct=False, ledger=None):
    """confirm yields (receipts, random arm, chosen outcome) once per record.

    direct uses only success frequencies per selected arm and marginal cue.
    ledger is a diagnostic count from the uncompressed discovery sample.
    """
    probes = propose(archive, direct=direct)
    right = {k: v.copy() for k, v in archive.last.items()}
    cells, by_arm = {}, {}
    for events, action, reward in confirm:
        tail = events[-1]
        z = contrast(action, reward)
        record(right, tail, z)
        if tail in probes and probes[tail].test(events):
            record(cells, tail, z)
            record(by_arm, (tail, action), 2*reward-1)
    defaults = {k for k, v in right.items() if enough(v)}
    rules = {}
    stats = Counter(candidates=len(probes))
    for key, probe in probes.items():
        base = key in defaults
        first = cells.get(key, (0, 0))
        if direct:
            # Independent smoothed task success rates, no attribution interval.
            def mean(a):
                data = by_arm.get((key, a), (0, 0))
                return (data[0]+1)/(sum(data)+2)
            allow = mean(1-int(base)) > mean(int(base))
        else:
            lo, hi = probe.low, probe.high
            if ledger is not None:
                lo = hi = ledger.get(key, 0)
            if base:
                lo, hi = reverse((lo, hi))
            v = -net(first) if base else net(first)
            stats["unresolved"] += lo <= 0 < hi
            stats["observed"] += sum(first) > 0
            stats["blocked_by_history"] += v > sqrt(sum(first)) and lo+v <= 0
            allow = v > sqrt(sum(first)) and lo+v > 0
        if allow:
            rules[key] = probe.word, probe.present
    machine = Machine(defaults, rules)
    wire = [archive.packet(), sorted((k, vars(v)) for k, v in probes.items()),
            sorted(cells.items()), sorted(by_arm.items()), sorted(right.items())]
    stats.update(adopted=len(rules), program=size(machine.packet()),
                 evidence=size(wire), states=len(machine.states), bits=len(machine.index))
    return Machine.restore(machine.packet()), stats
