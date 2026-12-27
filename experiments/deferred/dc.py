"""A single-feedback development study on DC-Bench. Standard library only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import blake2b
import json
from pathlib import Path
from random import Random
import sys
from typing import NamedTuple
from zlib import crc32

from experiments.rebirth.bench import DOMAINS, fingerprints, normalize, partition


ALPHABET = 32
MASK = (1 << ALPHABET) - 1
SIZE = (32 + 6 + 32 * (5 + 32) + 7) // 8  # bytes
CAPACITY = (8 * SIZE - 9) // 5
ROUNDS, RIDGE, SEED = 4, 2.0, 271828
MODES = ("deferred", "blind", "fixed", "window", "shuffle")


class Program(NamedTuple):
    flip: int
    reset: int
    ones: int  # subset of reset


class Summary(NamedTuple):
    parity: int
    recent: tuple  # (one-hot letter, parity of the strictly later suffix)

    def read(self, program):
        flip, reset, ones = program
        if reset:
            for letter, suffix in self.recent:
                if reset & letter:
                    return int(bool(ones & letter)) ^ ((flip & suffix).bit_count() & 1)
        return (flip & self.parity).bit_count() & 1


def events(history):
    """Emit one action, then changed screen lines, in a deterministic order."""
    previous = set()
    for step in history:
        yield crc32(normalize(step["action"]).encode()) % 16
        current = {normalize(line) for line in step["text"].splitlines() if line.strip()}
        for sign, changes in (("-", previous - current), ("+", current - previous)):
            for line in sorted(changes):
                yield 16 + crc32((sign + line).encode()) % 16
        previous = current


def seal(stream):
    """Two independent records for the study, each constructed in one pass."""
    parity = window = count = 0
    latest = {}
    limit = (1 << (5 * CAPACITY)) - 1
    for letter in stream:
        if not 0 <= letter < ALPHABET:
            raise ValueError("letter outside alphabet")
        parity ^= 1 << letter
        latest.pop(letter, None)
        latest[letter] = parity
        window = ((window << 5) | letter) & limit
        count += 1
    packed = (len(latest) << 32) | parity
    for letter, after in latest.items():  # newest ends up at the low end
        packed = (packed << 37) | ((parity ^ after) << 5) | letter
    window |= min(count, CAPACITY) << (5 * CAPACITY)
    return packed.to_bytes(SIZE, "little"), window.to_bytes(SIZE, "little"), count


def unpack(record, window=False):
    value = int.from_bytes(record, "little")
    if window:
        count = value >> (5 * CAPACITY)
        letters = ((value >> (5 * i)) & 31 for i in reversed(range(count)))
        return unpack(seal(letters)[0])
    # The six-bit count and final parity precede the rows. A nonempty header
    # has at least 33 bits, so appending even one row exceeds 38 bits.
    recent = []
    while value >= (1 << 38):
        recent.append((1 << (value & 31), (value >> 5) & MASK))
        value >>= 37
    if len(recent) != value >> 32:
        raise ValueError("invalid record size")
    return Summary(value & MASK, tuple(recent))


def extend(p):
    """All one-letter extensions. Reset-to-zero alone is a constant test."""
    flip, reset, ones = p
    for i in range(ALPHABET):
        bit = 1 << i
        if bit & (flip | reset):
            continue
        yield Program(flip | bit, reset, ones)
        yield Program(flip, reset | bit, ones | bit)
        if flip | reset:
            yield Program(flip, reset | bit, ones)


EMPTY = Program(0, 0, 0)


def fixed_bank():
    """Precommit one bank with the greedy search's maximum tests per round."""
    rng = Random(SEED)
    bank = list(extend(EMPTY))
    for depth in (2, 3):
        target = len(bank) + 3 * (ALPHABET - depth + 1)
        while len(bank) < target:
            p = EMPTY
            for _ in range(depth):
                p = rng.choice(list(extend(p)))
            if p not in bank:
                bank.append(p)
    return tuple(bank)


FIXED = fixed_bank()


@dataclass
class Model:
    prior: float
    base: dict
    rules: list

    def predict(self, menu, x):
        values = [(x.read(p), weights) for p, weights in self.rules]

        def score(a):
            result = self.base.get(a, self.prior)
            for value, weights in values:
                if a in weights:
                    mean, slope = weights[a]
                    result += slope * (value - mean)
            return result

        return max(menu, key=score)

    def dense_bytes(self):
        # uint16 action count, uint8 rule count, float64 prior, 2 bits/letter.
        k = len(self.rules)
        return 11 + 8 * k + len(self.base) * (16 + 16 * k)


def projection(groups, p):
    """One centered ridge coefficient per logged action, with a shared test."""
    gain, weights = 0.0, {}
    for a, rows in groups.items():
        on = total = inside = 0
        for x, residual in rows:
            total += residual
            if x.read(p):
                on += 1
                inside += residual
        if 0 < on < len(rows):
            mean = on / len(rows)
            cov = inside - mean * total
            slope = cov / (on * (1 - mean) + RIDGE)
            gain += cov * slope
            weights[a] = mean, slope
    return gain, weights


def fit(log, mode, seed):
    """Only (one sealed record, sampled action hash, one reward bit) per row."""
    rng = Random(seed)
    actions = defaultdict(list)
    for record, a, y in log:
        actions[a].append((record, y))
    prior = (1 + sum(y for _, _, y in log)) / (2 + len(log))
    base, groups = {}, {}
    for a, entries in actions.items():
        ys = [y for _, y in entries]
        base[a] = (sum(ys) + RIDGE * prior) / (len(ys) + RIDGE)
        # Centered tests have zero covariance for constant outcomes.
        if mode == "blind" or min(ys) == max(ys):
            continue
        if mode == "shuffle":
            rng.shuffle(ys)
        groups[a] = [[unpack(record, mode == "window"), y - base[a]]
                     for (record, _), y in zip(entries, ys)]
    model = Model(prior, base, [])
    tested = 0
    if groups:
        for _ in range(ROUNDS):
            best, gain, weights = EMPTY, 0.0, {}
            for _ in range(1 if mode == "fixed" else 3):
                start = best
                for p in FIXED if mode == "fixed" else extend(start):
                    tested += 1
                    value, params = projection(groups, p)
                    if value > gain + 1e-12:
                        best, gain, weights = p, value, params
                if start == best:
                    break
            if best == EMPTY:
                break
            model.rules.append((best, weights))
            for a, (mean, slope) in weights.items():
                for row in groups[a]:
                    row[1] -= slope * (row[0].read(best) - mean)
    stats = dict(tests=tested, rules=len(model.rules), dense_bytes=model.dense_bytes(),
                 multi_letter=sum((p.flip | p.reset).bit_count() > 1 for p, _ in model.rules))
    return model, stats


def key(action):
    return blake2b(action.encode(), digest_size=8).digest()


def dataset(root, domain, seed):
    """Evaluator boundary. Stream both test histories, log only one random arm."""
    with (root / f"{domain}_pairs.jsonl").open(encoding="utf-8") as fp:
        folds, n_groups = partition(map(json.loads, fp))
    rng = Random(seed)
    cost, trials, tests = Counter(groups=n_groups), [], []
    seen = set()
    with (root / f"{domain}_mem.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            record = json.loads(line)
            seen.add(record["pair_id"])
            fold = folds["text", record["task"]]
            menu = tuple(sorted(map(key, record["action_set"])))
            if len(menu) != len(set(menu)) or not menu:
                raise ValueError("duplicate or empty menu")
            chosen, action = rng.randrange(2), rng.choice(menu)
            sides = []
            for i, side in enumerate(("A", "B")):
                summary, window, count = seal(events(record["arms"][side]))
                accepted = frozenset(map(key, record["answers_" + side.lower()]))
                if not accepted <= set(menu):
                    raise ValueError("invalid evaluator labels")
                sides.append((summary, window, accepted))
                cost.update(arms=1, events=count, truncated=int(count > CAPACITY),
                            kept_events=min(CAPACITY, count), bytes_per_method=SIZE)
                if i == chosen:
                    reward = int(action in accepted)
                    trials.append((fold, summary, window, action, reward))
                    cost.update(feedback_bits=1, successes=reward)
            tests.append((fold, menu, sides))
            del record, line
    if len(tests) != 100 or len(seen) != 100:
        raise ValueError("expected 100 distinct pairs")
    return trials, tests, cost


def evaluate(models, menu, sides, metrics):
    hits = {mode: [] for mode in models}
    for summary, window, accepted in sides:
        x, recent = unpack(summary), unpack(window, True)
        for name, model in models.items():
            view = None if name == "blind" else (recent if name == "window" else x)
            hits[name].append(int(model.predict(menu, view) in accepted))
    for name, row in hits.items():
        base, proposed = hits["blind"], hits["deferred"]
        metrics[name].update(
            arms=sum(row), pairs=int(all(row)),
            fixed=sum(a > b for a, b in zip(row, base)),
            broken=sum(a < b for a, b in zip(row, base)),
            deferred_fixes=sum(a > b for a, b in zip(proposed, row)),
            deferred_breaks=sum(a < b for a, b in zip(proposed, row)),
            deferred_gains_pair=int(all(proposed) and not all(row)),
            deferred_loses_pair=int(all(row) and not all(proposed)))


def study(root):
    results, totals, costs = {}, defaultdict(Counter), Counter()
    for i, domain in enumerate(DOMAINS):
        seed = SEED + 100 * i
        trials, tests, cost = dataset(root, domain, seed)
        folds, metrics = [], defaultdict(Counter)
        for fold in range(5):
            train = [row[1:] for row in trials if row[0] != fold]
            Random(seed + 10 + fold).shuffle(train)
            models, stats = {}, {}
            for mode in MODES:
                log = [(None if mode == "blind" else w if mode == "window" else s, a, y)
                       for s, w, a, y in train]
                models[mode], stats[mode] = fit(log, mode, seed + 20 + fold)
            folds.append(dict(train=len(train), successes=sum(row[-1] for row in train),
                              holdout=len(tests) - len(train), models=stats))
            for group, menu, sides in tests:
                if group == fold:
                    evaluate(models, menu, sides, metrics)
        results[domain] = dict(cost=cost, folds=folds, metrics=metrics)
        for mode, row in metrics.items():
            totals[mode].update(row)
        costs.update(cost)
    return dict(seed=SEED, record_bytes=SIZE, window_letters=CAPACITY, rounds=ROUNDS,
                ridge=RIDGE, by_domain=results, total=totals, cost=costs, files=fingerprints(root))


if __name__ == "__main__":
    result = study(Path(sys.argv[1]))
    Path(__file__).with_name("dc.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(result["cost"])
    for mode, row in result["total"].items():
        print(mode, row)
