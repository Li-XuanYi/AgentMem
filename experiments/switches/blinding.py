"""A byte-stream control with a small, explicit hypothesis class.

No schema, observation graph, token examples or hand-coded order/receipt tests
are supplied to the learner. A trial tests a prefix of a streaming 16-bit
token fingerprint, conditional on earlier tests NOT having fired. All token
matches are hypotheses, including accidental collisions.
"""

from math import log, sqrt
from random import Random
from struct import pack, unpack_from


def update(value, x, multiplier):
    if 65 <= x <= 90:
        x += 32
    if 97 <= x <= 122 or 48 <= x <= 57 or x == 95:
        return (value*multiplier+x) & 65535
    return None


def tokens(frames, multiplier):
    """Evaluator-side cache of the same scanner. No learner access."""
    found = set()
    value = None
    for frame in frames:
        for x in frame+b"\n":
            after = update(value or 0, x, multiplier)
            if after is None and value is not None:
                found.add(value)
            value = after
    return found


def encode(multiplier, rules):
    # multiplier, current fingerprint, inside token, best hit, number of rules
    return pack("<HHBBB", multiplier, 0, 0, len(rules), len(rules)) + b"".join(
        pack("<BHb", width, value, sign) for width, value, sign in rules)


def feed(buf, chunk):
    """Safe to compact in the middle of a word. Only buf survives."""
    multiplier, value, active, best, n = unpack_from("<HHBBB", buf)
    if len(buf) != 7+4*n or best > n:
        raise ValueError("invalid checkpoint")
    for x in chunk:
        after = update(value, x, multiplier)
        if after is None:
            if active:
                for j in range(best):
                    width, code = unpack_from("<BH", buf, 7+4*j)
                    if value & ((1 << width)-1) == code:
                        best = j
                        break
            value = active = 0
        else:
            value, active = after, 1
    return pack("<HHBBB", multiplier, value, active, best, n)+buf[7:]


def predict(buf, frames, step):
    # No earlier frame is accessible to the byte-level reader.
    for frame in frames:
        for pos in range(0, len(frame), step):
            buf = feed(buf, frame[pos:pos+step])
        buf = feed(buf, b"\n")
    _, _, _, best, n = unpack_from("<HHBBB", buf)
    return 0 if best == n else unpack_from("<b", buf, 10+4*best)[0]


def hit(words, width, value):
    return any(w & ((1 << width)-1) == value for w in words)


def evaluate(words, rules):
    return next((sign for width, value, sign in rules if hit(words, width, value)), 0)


class Bank:
    """Simulator only. The public method returns ONE signed mean per batch.

    Rather than executing a tool repeatedly on identical inputs, draw
    fresh iid job indices, orientation and action coins on a frozen table.
    """

    def __init__(self, rows, modifier, seed):
        self._rows = [(tokens(r["frames"], modifier), r["rewards"]) for r in rows]
        self._rng = Random(seed)
        self.samples = self.queries = 0

    def query(self, rules, width, code, count):
        # This makes the intervention a newly generated conditional test.
        # Eligible iff all previously accepted rules abstain.
        population = [(evaluate(words, rules) == 0 and hit(words, width, code), y)
                      for words, y in self._rows]
        result = 0
        for _ in range(count):
            eligible, y = self._rng.choice(population)
            s = self._rng.getrandbits(1)
            choice = s if eligible else self._rng.getrandbits(1)
            result += (2*s-1)*(2*y[choice]-1)
        self.samples += count
        self.queries += 1
        return result/count


def discover(query, *, first=6, final=16, screen=1024, audit=16384,
             rounds=6, alpha=.05, beam=3, stop=True):
    """Only a scalar query interface. Split ambiguous token classes by one bit."""
    rules, history = [], []
    threshold = sqrt(2*log(rounds/alpha)/audit)
    for _ in range(rounds):
        pool = list(range(1 << first))
        for width in range(first, final+1):
            measured = [(query(rules, width, v, screen), v) for v in pool]
            ranked = sorted(measured, key=lambda p: -abs(p[0]))[:beam]
            pool = [v+(b << width) for _, v in ranked for b in (0, 1)]
        evidence, code = ranked[0]
        sign = 1 if evidence > 0 else -1
        gain = sign*query(rules, final, code, audit)
        history.append(dict(advantage=gain/2, lower=(gain-threshold)/2))
        if gain <= threshold:
            if stop:
                break
            continue
        rules.append((final, code, sign))
    return rules, history
