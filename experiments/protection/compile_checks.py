"""A controlled test of compiling reusable compression checks from end rewards.

Run with Python 3.11+. No model, task logs, network or third-party dependency.
Only the simulator sees the hidden role transitions and terminal answer.
"""

import json
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import log, sqrt
from random import Random

SLOTS = range(4)
SIGNS = (-1, 1)
PERM = (0, 2, 1, 3)  # hidden application semantics, simulator only


def words(length):
    return product(SLOTS, repeat=length)


def advance(role, event, perm=PERM):
    """A legal rebinding, followed by a scope change."""
    return (perm[role] + event) % 4


def truth(path, perm=PERM):
    role = 0
    for event in path:
        role = advance(role, event, perm)
    return 1 if role < 2 else -1


def query(mask, event):
    """A membership test on the one relation missing from a draft."""
    return 1 - 2 * ((mask & event).bit_count() % 2)


def character(plan, path):
    value = 1
    for mask, event in zip(plan, path, strict=True):
        value *= query(mask, event)
    return value


def assay(samples, seed, shuffled=False, perm=PERM):
    """Run serial randomized write policies. Retain only per-arm win counts."""
    rng = Random(seed)
    shuffle_rng = Random(seed + 12345)
    cells = {}
    for length in (1, 2, 3):
        arms = [(p, b) for p in words(length) for b in SIGNS]
        wins = Counter()
        for plan, polarity in arms:
            for _ in range(samples):
                # Simulator: expose one local comparison per boundary.
                role = 0
                live = polarity
                for mask in plan:
                    event = rng.randrange(4)
                    live *= query(mask, event)
                    role = advance(role, event, perm)
                # Public late permutation of two actual targets.
                route = rng.choice(SIGNS)
                reward = int(live * route == (1 if role < 2 else -1) * route)
                wins[plan, polarity] += reward
        if shuffled:
            # Exact redistribution within horizon, preserving the reward count.
            good = sum(wins.values())
            left = samples * len(arms)
            for arm in arms:
                n = 0
                for _ in range(samples):
                    win = shuffle_rng.randrange(left) < good
                    good -= win
                    left -= 1
                    n += win
                wins[arm] = n
        for plan in words(length):
            cells[plan] = (wins[plan, 1] - wins[plan, -1]) / samples
    return cells


def invert(cells):
    """Unnormalized Walsh inversion. Magnitudes assume uniform event paths."""
    return {
        x: sum(character(p, x) * cells[p] for p in words(len(x))) for x in cells
    }


def sign(x):
    return 1 if x > 0 else -1


def signature(values, prefix):
    return tuple(sign(values[prefix + z]) for z in [()] + list(words(1)))


@dataclass(frozen=True)
class Checker:
    # A live code contains the current write and one future test answer.
    initial: tuple
    update: tuple
    output: tuple
    challenge: int

    def probes(self, state):
        """Compile two sets of roles whose answers directly encode the new state."""
        row = self.initial if state is None else self.update[state]
        return tuple(sum(1 << i for i, target in enumerate(row) if target & bit)
                     for bit in (1, 2))

    def protect(self, state, before, draft):
        # Each sandbox result is the bit set of roles that allow a dry run.
        changed = before ^ draft
        if changed.bit_count() != 1 or changed >= 16:
            raise ValueError("expected exactly one changed role among four")
        low, high = self.probes(state)
        return int(bool(low & changed)) + 2 * int(bool(high & changed))

    def review(self, state, before, draft, proposal):
        """Return the protected code and a distinguishing continuation, if any."""
        reference = self.protect(state, before, draft)
        if proposal == reference:
            return proposal, None
        if self.output[proposal] != self.output[reference]:
            return reference, ()
        # Derive the rejecting test from the learned continuation, no oracle.
        row = self.update
        if self.output[row[proposal][self.challenge]] == self.output[row[reference][self.challenge]]:
            raise ValueError("unverified future distinction")
        return reference, (self.challenge,)

    def read(self, path):
        state = None
        for event in path:
            state = self.protect(state, 1 << event, 0)
        return self.output[state]


def compile_checker(values, radius=0.0):
    """Abstain on uncertain effects, contradictory transitions or missing states."""
    if any(abs(v) <= radius for v in values.values()):
        return None
    profiles = sorted({signature(values, (i,)) for i in SLOTS})
    first = tuple(profiles.index(signature(values, (i,))) for i in SLOTS)
    table = {}
    for i in SLOTS:
        targets = [signature(values, (i, j)) for j in SLOTS]
        if any(t not in profiles for t in targets):
            return None
        row = tuple(profiles.index(t) for t in targets)
        if table.setdefault(first[i], row) != row:
            return None
    # This pilot's extrapolation certificate requires all four states.
    if len(profiles) != 4:
        return None
    # Only admit an encoding whose second bit has an executable interpretation.
    # Prefer the future test with the largest weakest estimated effect.
    feasible = []
    for c in SLOTS:
        codes = tuple(int(p[0] > 0) + 2 * int(p[1 + c] > 0) for p in profiles)
        if len(set(codes)) == 4:
            margin = min(abs(values[i, c]) for i in SLOTS)
            feasible.append((margin, c, codes))
    if not feasible:
        return None
    _, challenge, codes = max(feasible)
    order = sorted(range(4), key=codes.__getitem__)
    return Checker(tuple(codes[k] for k in first),
                   tuple(tuple(codes[k] for k in table[j]) for j in order),
                   tuple(profiles[j][0] for j in order), challenge)


def witness(values, i, j):
    """Best shared suffix witnessing a benefit from separating two prefixes."""
    def gain(suffix):
        a, b = values[(i,) + suffix], values[(j,) + suffix]
        return (abs(a) + abs(b) - abs(a + b)) / 2

    options = [()] + list(words(1))
    best = max(options, key=gain)
    return best, gain(best)


def evaluate(checker, horizon, perm=PERM):
    """Exact paired rates by propagating a joint distribution, not sampling."""
    # A fixed no-transfer baseline copies the last role bit (event < 2).
    counts = Counter({(0, None, 0): 1})
    for _ in range(horizon):
        after = Counter()
        for (role, state, _), count in counts.items():
            for event in SLOTS:
                kept = checker.protect(state, 1 << event, 0)
                after[advance(role, event, perm), kept, event] += count
        counts = after
    total = 4**horizon
    ok = base = harmed = 0
    for (role, state, last), count in counts.items():
        expected = 1 if role < 2 else -1
        correct = checker.output[state] == expected
        baseline = (last < 2) == (role < 2)
        ok += count * correct
        base += count * baseline
        harmed += count * (baseline and not correct)
    return dict(success=ok / total, last=base / total, negative_transfer=harmed / total)


def radius(samples, alpha=0.05):
    # Each inversion combines 2 * 4**length independent [0,1] means.
    return sqrt(64 * log(2 * 84 / alpha) / samples)


def run(samples=4096, seed=17):
    measured = assay(samples, seed)
    estimates = invert(measured)
    bound = radius(samples)
    checker = compile_checker(estimates, bound)
    placebo = compile_checker(invert(assay(samples, seed, True)), bound)
    return {
        "seed": seed, "episodes_per_arm": samples,
        "episodes_per_condition": 2 * len(measured) * samples,
        "simultaneous_radius": round(bound, 5),
        "shuffled_abstained": placebo is None,
        "states": len(checker.output) if checker else None,
        "example_witness_0_1": witness(estimates, 0, 1),
        "nominal": {t: evaluate(checker, t) for t in (4, 8, 16)} if checker else None,
        "changed_rule": evaluate(checker, 8, (0, 1, 2, 3)) if checker else None,
    }


def trace_control(seed=17):
    """When one byte can hold the whole 3-event trace, count direct labels."""
    rng = Random(seed)
    values = {}
    jobs = 0
    for length in (1, 2, 3):
        seen = {}
        for _ in range(1024):
            packed = role = 0
            for _ in range(length):
                event = rng.randrange(4)
                packed = packed * 4 + event
                role = advance(role, event)
            arm = rng.choice(SIGNS)
            won = arm == (1 if role < 2 else -1)
            # This control can see and decode the saved path and arm.
            x = tuple((packed >> (2 * i)) & 3 for i in reversed(range(length)))
            seen[x] = arm if won else -arm
            jobs += 1
        values.update(seen)
    return jobs, compile_checker(values) if len(values) == 84 else None


if __name__ == "__main__":
    jobs, direct = trace_control()
    print(json.dumps({"assays": [run(1024), run()],
                      "direct_trace": {"episodes": jobs, "length_16":
                                       evaluate(direct, 16) if direct else None}}, indent=2))
