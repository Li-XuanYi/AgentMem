"""The learner gets an event vocabulary and a factory for binary trials."""

from dataclasses import dataclass
from itertools import product
from json import dumps


@dataclass(frozen=True)
class Policy:
    a: tuple
    b: tuple
    mask: int

    def read(self, state):
        return self.mask >> state & 1


def programs(width):
    """All total update functions, with two distinct entry states named 0, 1."""
    rows = list(product(range(width), repeat=width))
    for a in rows:
        for b in rows:
            # Quotient the symmetry between unused names 2 and 3.
            if width == 4:
                swap = (0, 1, 3, 2)
                other = tuple(swap[row[i]] for row in (a, b) for i in swap)
                if other < a + b:
                    continue
            for mask in range(1 << width):
                yield Policy(a, b, mask)


@dataclass(frozen=True)
class Program:
    policies: tuple
    tests: tuple
    rows: tuple
    choices: tuple

    def pack(self):
        return dumps([[(p.a, p.b, p.mask) for p in self.policies],
                      self.tests, self.rows, self.choices], separators=(",", ":")).encode()

    @classmethod
    def unpack(cls, blob):
        from json import loads
        bank, tests, rows, choices = loads(blob)
        return cls(tuple(Policy(tuple(a), tuple(b), m) for a, b, m in bank),
                   tuple(map(tuple, tests)), tuple(map(tuple, rows)), tuple(choices))

    def state(self, events):
        s = 0
        for e in events:
            s = self.rows[s][e]
        return s


class Search:
    def __init__(self, prepare, checks=48, limit=4):
        self.prepare = prepare
        self.checks = checks
        self.limit = limit
        self.bank = []
        self.memo = {}
        self.report = []
        self.total = 0

    def identify(self, word):
        if word in self.memo:
            return self.memo[word]
        score = self.prepare(word)

        def accepts(policy):
            for _ in range(self.checks):
                self.total += 1
                if not score(policy):
                    return False
            return True

        for i, prior in enumerate(self.bank):
            if accepts(prior):
                self.memo[word] = i
                return i
        # The counterexample refutes all previously installed programs.
        i = len(self.bank)
        for width in range(2, self.limit + 1):
            start = self.total
            for count, candidate in enumerate(programs(width), 1):
                if accepts(candidate):
                    self.bank.append(candidate)
                    self.memo[word] = i
                    self.report.append((word, width, count, self.total - start, True))
                    return i
            self.report.append((word, width, count, self.total - start, False))
        raise ValueError("No passing program at the current state limit")

    def fit(self, alphabet, depth=2):
        """Refine using differences in which late policy passes a fresh trial."""
        events = tuple((e,) for e in range(alphabet))
        sample = [w for d in range(depth + 1)
                  for w in product(range(alphabet), repeat=d)]
        tests = [()]
        changes = []
        while True:
            def signature(w):
                return tuple(self.identify(w + t) for t in tests)

            representatives = {}
            for w in sample:
                representatives.setdefault(signature(w), w)
            signatures = {sig: i for i, sig in enumerate(representatives)}
            change = None
            for w in sample:
                r = representatives[signature(w)]
                for e in events:
                    s, t = signature(w + e), signature(r + e)
                    if s != t:
                        j = next(j for j in range(len(s)) if s[j] != t[j])
                        change = e + tests[j]
                        changes.append([r, w, change, t[j], s[j]])
                        tests.append(change)
                        break
                    if s not in representatives:
                        sample.append(w + e)
                        change = ()
                        break
                if change is not None:
                    break
            if change is None:
                rows = tuple(tuple(signatures[signature(w + e)] for e in events)
                             for w in representatives.values())
                return (Program(tuple(self.bank), tuple(tests), rows,
                                tuple(s[0] for s in representatives)), changes)
