"""Learn word-triggered tests. A cell denotes a map from future receipts to actions."""

from collections import Counter
from dataclasses import dataclass
from math import ceil


def bits(n):
    while n:
        bit = n & -n
        yield bit.bit_length()-1
        n ^= bit


@dataclass(frozen=True, order=True)
class Cell:
    possible: int
    pending: int = 0

    def observe(self, slot):
        if not self.possible:
            return self
        return Cell(self.possible, self.pending | (1 << slot))

    def settle(self, slot, action, won):
        if not self.pending >> slot & 1:
            return self
        alive = self.possible & ((1 << action) if won else ~(1 << action))
        return Cell(alive, self.pending ^ (1 << slot) if alive else 0)

    def requires(self, label, actions):
        if not self.possible >> label & 1:
            raise ValueError("label already refuted")
        return {i: int(actions[i] == label) for i in bits(self.pending)}


def separation_plan(left, right):
    """Pick a surviving label and one necessary counter-receipt, if any."""
    choices = []
    for side, (a, b) in enumerate(((left, right), (right, left))):
        exclusive = a.possible & ~b.possible
        if exclusive:
            choices.append((a.pending.bit_count(), side, next(bits(exclusive)), None))
        elif a.possible and b.pending & ~a.pending:
            choices.append((1+a.pending.bit_count(), side, next(bits(a.possible)),
                            next(bits(b.pending & ~a.pending))))
    return min(choices, default=None)


def certificate(left, right, actions):
    """Shortest partial receipt assignment proving directional separation.

    Return (number of receipts, surviving side, label, sorted requirements).
    The test is hypothetical. Only observed receipts are used for learning.
    """
    plan = separation_plan(left, right)
    if plan is None:
        return None
    cost, side, label, extra = plan
    needs = (left, right)[side].requires(label, actions)
    if extra is not None:
        needs[extra] = int(actions[extra] != label)
    return cost, side, label, tuple(sorted(needs.items()))


def pack_ints(values, width):
    buf = bytearray()
    acc = shift = 0
    for value in values:
        if value < 0 or value.bit_length() > width:
            raise ValueError("field overflow")
        acc |= value << shift
        shift += width
        while shift >= 8:
            buf.append(acc & 255)
            acc >>= 8
            shift -= 8
    if shift:
        buf.append(acc)
    return bytes(buf)


def unpack_ints(raw, count, width):
    acc = shift = pos = 0
    for _ in range(count):
        while shift < width:
            acc |= raw[pos] << shift
            pos += 1
            shift += 8
        yield acc & ((1 << width)-1)
        acc >>= width
        shift -= width


class Pool:
    """Resident groups indexed by their response to all unfinished jobs.

    Slot numbers are assigned by a caller. A new task may reuse a settled slot.
    """

    def __init__(self, n_actions, slots):
        self.n_actions, self.slots = n_actions, slots
        self.initial = Cell((1 << n_actions)-1)
        self.groups = {}
        self.actions = [None]*slots
        self.splits = self.merges = 0

    def start(self, slot, action):
        if self.actions[slot] is not None or not 0 <= action < self.n_actions:
            raise ValueError("slot busy or invalid action")
        self.actions[slot] = action

    def _put(self, dst, state, terms):
        if terms:
            if state in dst:
                self.merges += 1
            dst.setdefault(state, set()).update(terms)

    def event(self, slot, tokens):
        if self.actions[slot] is None:
            raise ValueError("slot not active")
        unseen = set(tokens)
        out = {}
        for cell, terms in self.groups.items():
            hits = terms.intersection(tokens)
            unseen.difference_update(hits)
            new = cell.observe(slot)
            if not hits or new == cell:
                self._put(out, cell, terms)
                continue
            self.splits += int(len(hits) < len(terms))
            self._put(out, cell, terms-hits)
            self._put(out, new, hits)
        self._put(out, self.initial.observe(slot), unseen)
        self.groups = out

    def receive(self, slot, won):
        action = self.actions[slot]
        if action is None or won not in (0, 1):
            raise ValueError("no pending action or not a receipt bit")
        out = {}
        for old, terms in self.groups.items():
            self._put(out, old.settle(slot, action, won), terms)
        self.groups = out
        self.actions[slot] = None

    def program(self):
        # Do not expose any undecided assignment to the deployed voter.
        return {term: next(bits(cell.possible))
                for cell, terms in self.groups.items()
                if cell.possible.bit_count() == 1 and not cell.pending
                for term in terms}

    def snapshot(self):
        # Shared interpreter, task order and fixed slot capacity are external.
        # Width includes every bit of the unfinished-task axis.
        names = sorted((t, c) for c, group in self.groups.items() for t in group)
        book = b"".join(t.encode("ascii")+b"\0" for t, _ in names)
        if len(book) >= 2**32 or len(names) >= 2**16:
            raise ValueError("vocabulary limit")
        head = len(book).to_bytes(4, "little")+book
        head += pack_ints((self.n_actions if a is None else a for a in self.actions),
                          self.n_actions.bit_length())
        states = sorted(self.groups)
        table = {s: i for i, s in enumerate(states)}
        size = self.slots+self.n_actions
        rows = pack_ints((s.pending << self.n_actions | s.possible for s in states), size)
        address = pack_ints((table[c] for _, c in names), max(0, len(states)-1).bit_length())
        packed = head+len(states).to_bytes(2, "little")+rows+address
        flat = len(head)+ceil(len(names)*size/8)
        return packed, flat

    @classmethod
    def resume(cls, n_actions, slots, data):
        obj = cls(n_actions, slots)
        end = 4+int.from_bytes(data[:4], "little")
        names = data[4:end].decode("ascii").split("\0")[:-1]
        labels = unpack_ints(data[end:], slots, n_actions.bit_length())
        obj.actions = [None if v == n_actions else v for v in labels]
        end += ceil(slots*n_actions.bit_length()/8)
        n = int.from_bytes(data[end:end+2], "little")
        end += 2
        width = n_actions+slots
        rows = [Cell(x & ((1 << n_actions)-1), x >> n_actions)
                for x in unpack_ints(data[end:], n, width)]
        end += ceil(n*width/8)
        indexes = unpack_ints(data[end:], len(names), max(0, n-1).bit_length())
        for name, index in zip(names, indexes):
            obj.groups.setdefault(rows[index], set()).add(name)
        if obj.snapshot()[0] != data:
            raise ValueError("invalid checkpoint")
        return obj


def vote(program, events):
    seen = set()
    for event in events:
        seen.update(t for t in event if t in program)
    counts = Counter(program[t] for t in seen)
    return min(counts, key=lambda a: (-counts[a], a), default=0)
