"""Learn local predicates from terminal interventions over anonymous events.

A test is a future word. Its value is the better of two final actions after
that word. Registers, their arities and transitions are outputs of discovery.
Only single-ID events and equality of IDs are assumed by the interface.
"""

from dataclasses import dataclass
from itertools import permutations, combinations
import json


def arity(word):
    return max((p for _, p in word), default=-1) + 1


def rename(word, keys):
    return tuple((op, keys[i]) for op, i in word)


def refs(tests, size):
    for number, word in enumerate(tests):
        for keys in permutations(range(size), arity(word)):
            yield (number, keys), rename(word, keys)


def table(mask, a, b, full):
    """Bit-parallel truth table, indexed by 2*a+b."""
    result = 0
    for i, region in enumerate((~a & ~b, ~a & b, a & ~b, a & b)):
        if mask & (1 << i):
            result |= region
    return result & full


def fit(target, columns, full):
    if target in (0, full):
        return (15 if target else 0,)
    for key, val in columns:
        if target == val:
            return (12, key)
        if target == full ^ val:
            return (3, key)
    for (left, a), (right, b) in combinations(columns, 2):
        code = 0
        complete = True
        for i, region in enumerate((~a & ~b, ~a & b, a & ~b, a & b)):
            region &= full
            if not region:
                complete = False
            elif target & region == region:
                code |= 1 << i
            elif target & region:
                break
        else:
            if complete:
                return (code, left, right)
    return None


def collision(target, columns, count):
    """A local indistinguishability witness, independent of formula size."""
    seen = {}
    for i in range(count):
        signature = tuple((v >> i) & 1 for _, v in columns)
        j = seen.setdefault(signature, i)
        if ((target >> i) ^ (target >> j)) & 1:
            return j, i
    return None


@dataclass
class Program:
    tests: tuple
    initial: tuple
    rules: dict
    births: tuple

    def pack(self):
        # Exclude training indices, include the probes that define each field.
        obj = [self.tests, self.initial, [(*key, rule) for key, rule in self.rules.items()]]
        return json.dumps(obj, separators=(",", ":")).encode()

    def layout(self, keys):
        return tuple((i, ids) for i, word in enumerate(self.tests)
                     for ids in permutations(keys, arity(word)))

    def dump(self, state):
        """Portable checkpoint. uint32 ID table, then one or two bits per cell."""
        from struct import pack
        keys = sorted(state[1])
        layout = self.layout(keys)
        values = [self.value(state, i, ids) for i, ids in layout]
        width = 2 if None in values else 1
        packed = sum((2 if v is None else v) << (width * j)
                     for j, v in enumerate(values))
        header = pack("<BI", width, len(keys)) + pack(f"<{len(keys)}I", *keys)
        return header + packed.to_bytes((width * len(values) + 7) // 8, "little")

    def restore(self, blob):
        from struct import unpack_from
        width, n = unpack_from("<BI", blob)
        keys = unpack_from(f"<{n}I", blob, 5)
        if width not in (1, 2) or list(keys) != sorted(set(keys)):
            raise ValueError("malformed header")
        layout = self.layout(keys)
        body = blob[5 + n * 4:]
        if len(body) != (width * len(layout) + 7) // 8:
            raise ValueError("malformed payload")
        encoded = int.from_bytes(body, "little")
        state = self.start(keys)
        for key in layout:
            v = encoded & ((1 << width) - 1)
            if v == 3:
                raise ValueError("invalid cell")
            state[0][key] = None if v == 2 else v
            encoded >>= width
        return state

    def value(self, state, i=0, ids=()):
        return state[0].get((i, ids), self.initial[i])

    def plan(self, keys, event, disable=None):
        """Ground just the non-identity assignments. Independent of history."""
        op, x = event
        if x not in keys:
            # A bank of reserved names must exist before the stream begins
            # if previous events can affect yet-unseen names.
            raise ValueError("unregistered entity")
        for i, ids in self.layout(keys):
            case = ids.index(x) if x in ids else len(ids)
            rkey = (op, i, case)
            if disable == rkey:
                continue
            rule = self.rules[rkey]
            if rule == (12, (i, tuple(range(len(ids))))):
                continue
            args = ids if case < len(ids) else ids + (x,)
            variables = [(j, tuple(args[p] for p in ix)) for j, ix in rule[1:]]
            yield (i, ids), rule[0], variables

    def step(self, state, event, disable=None, plans=None):
        """Simultaneous update. An optional scratch cache belongs to one run."""
        memory, keys = state
        if plans is None:
            changes = self.plan(keys, event, disable)
        else:
            cache_key = (id(self), tuple(sorted(keys)), event, disable)
            if cache_key not in plans:
                plans[cache_key] = tuple(self.plan(keys, event, disable))
            changes = plans[cache_key]
        edits = {}
        for dest, code, variables in changes:
            values = [memory.get(k, self.initial[k[0]]) for k in variables]
            if any(v is None for v in values):
                possible = {(code >> (2 * a + b)) & 1
                            for a in domain(values[0])
                            for b in domain(values[1] if len(values) == 2 else 0)}
                new = next(iter(possible)) if len(possible) == 1 else None
            else:
                a, b = (values + [0, 0])[:2]
                new = (code >> (2 * a + b)) & 1
            edits[dest] = new
        memory.update(edits)

    def start(self, entities, old=None):
        state = (dict(), set(entities))
        if old:
            previous, snapshot = old
            if snapshot[1] != state[1]:
                raise ValueError("different entity universes")
            for i, ids in self.layout(state[1]):
                word = self.tests[i]
                if word in previous.tests:
                    state[0][i, ids] = previous.value(snapshot, previous.tests.index(word), ids)
                else:
                    state[0][i, ids] = None
        return state


def domain(value):
    return (0, 1) if value is None else (value,)


def learn(alphabet, batch, max_fields=12, max_names=6):
    """batch.sign(word) gives one bit per calibration prefix. No state labels."""
    full = (1 << batch.count) - 1
    tests, births = [()], []
    while True:
        rules, failures, blocked = {}, [], []
        columns = {}
        for i, word in enumerate(tests):
            rank = arity(word)
            for case in range(rank + 1):
                width = max(rank, case + 1)
                if width > max_names:
                    raise ValueError("need a larger probe domain")
                if width not in columns:
                    columns[width] = [(k, batch.sign(w)) for k, w in refs(tests, width)]
                features = columns[width]
                for op in alphabet:
                    probe = ((op, case),) + word
                    target = batch.sign(probe)
                    rule = fit(target, features, full)
                    if rule is not None:
                        rules[op, i, case] = rule
                    else:
                        pair = collision(target, features, batch.count)
                        if pair is None:
                            blocked.append(probe)
                        else:
                            failures.append((width, probe, pair, target))
        if not failures:
            if blocked:
                raise ValueError("no collision proof: collect more prefixes or extend update grammar")
            initial = tuple(batch.initial(w) for w in tests)
            return Program(tuple(tests), initial, rules, tuple(births))
        if len(tests) >= max_fields:
            raise ValueError("field budget exhausted")
        width = min(row[0] for row in failures)
        candidates = [r for r in failures if r[0] == width]
        # Prefer a field explaining the most current discrepancies. A cheaper
        # existing explanation takes priority in the next round.
        def score(row):
            feature = ((len(tests), tuple(range(width))), row[-1])
            covered = sum(fit(other[-1], columns[width] + [feature], full) is not None
                          for other in candidates)
            return -covered, len(row[1]), row[1]

        _, probe, pair, _ = min(candidates, key=score)
        tests.append(probe)
        births.append((probe, pair))
