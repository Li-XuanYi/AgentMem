"""Matched twin protocol. The learner never receives stream content after the cut."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
from random import Random

from . import cookies
from .induce import fold


@dataclass(frozen=True)
class World:
    transitions: tuple
    answers: tuple
    initial: int
    decoding: tuple

    @property
    def k(self):
        return len(self.decoding)

    @property
    def q(self):
        return len(self.answers[0])

    def encode(self, words):
        return tuple(self.decoding.index(i) for i in words)


def environment(which, seed):
    rng = Random(seed)
    if which == "residue":
        k, states, q, initial = 6, 3, 3, 0
        step = lambda s, e: (s+e % 3) % 3
        answer = lambda s, i: int(s == i)
    elif which == "jar":
        k, states, q, initial = cookies.K, 9, cookies.Q, cookies.initial
        step, answer = cookies.step, cookies.answer
    else:
        raise ValueError(which)
    decoder = list(range(k))
    rng.shuffle(decoder)
    return World(tuple(tuple(step(s, decoder[e]) for e in range(k)) for s in range(states)),
                 tuple(tuple(answer(s, i) for i in range(q)) for s in range(states)),
                 initial, tuple(decoder))


class Twins:
    def __init__(self, world, seed, depth=128, accelerated=True, unmatched=False,
                 noise=0.):
        self.world = world
        self.rng = Random(seed)
        self.depth = depth
        self.accelerated = accelerated
        self.unmatched = unmatched
        self.noise = noise
        self.stats = Counter()
        self.expected_pairs = 0.

    def endpoints(self, windows, tail):
        # Separate environments. The only common information is fresh input.
        env, rng = self.world, self.rng
        def prefix():
            return rng.choices(range(env.k), k=self.depth)
        first = prefix()
        second = prefix() if self.unmatched else first
        suffix = [rng.randrange(env.k)] if tail else []
        q = rng.randrange(env.q)
        answers = []
        for start, window in zip((first, second), windows):
            s = fold(env.transitions, start, env.initial)
            s = fold(env.transitions, window, s)
            s = fold(env.transitions, suffix, s)
            a = rng.randrange(2)
            ok = int(a == env.answers[s][q]) ^ int(rng.random() < self.noise)
            answers.append((a, ok))
        return answers

    def __call__(self, plan):
        # The experimenter receives only flag matches and the two delayed
        # decisions. The discovery algorithm ignores all other receipts.
        rng, k = self.rng, self.world.k
        p = float(plan.probability)
        self.expected_pairs += 1/p
        if self.accelerated:
            # Geometric skipping has exactly the law of the accepted window.
            attempts = 1 if p == 1 else 1 + int(log1p(-rng.random())/log1p(-p))
            windows, flags = plan.windows(k, rng, accepted=True)
            tail = rng.randrange(2)
            results = self.endpoints(windows, tail)
            # All skipped suffix lengths are independent Bernoulli(1/2).
            tails = tail + rng.getrandbits(attempts-1).bit_count()
        else:
            attempts = tails = 0
            while True:
                attempts += 1
                windows, flags = plan.windows(k, rng)
                tail = rng.randrange(2)
                tails += tail
                results = self.endpoints(windows, tail)
                if all(flags):
                    break
        assert all(flags)
        self.stats.update(accepted=1, pairs=attempts, terminal_bits=2*attempts,
                          events=(2*self.depth+sum(map(len, windows)))*attempts+2*tails)
        return results

    def accounts(self):
        return dict(self.stats, expected_pairs_for_accepted_plans=round(self.expected_pairs, 3),
                    accelerated=self.accelerated, prefix=self.depth)


def fresh(world, rows, seed, limit, depth):
    """One paid controller state per fresh trial, one terminal action per trial."""
    rng = Random(seed)
    for _ in range(limit):
        old, new = world.initial, 0
        for _ in range(depth):
            e = rng.randrange(world.k)
            old = world.transitions[old][e]
            new = rows[new][e]
        q = rng.randrange(world.q)
        action = rng.randrange(2)
        yield new, q, action, int(action == world.answers[old][q])


def check_operators(world, rows, reps, depth):
    """Evaluator-only closure check and minimum observable separation."""
    env = world.transitions
    actual = [tuple(fold(env, word, i) for i in range(len(env))) for word in reps]
    if len(set(actual)) != len(actual) or any(
            actual[j] != tuple(env[s][e] for s in actual[i])
            for i, row in enumerate(rows) for e, j in enumerate(row)):
        return False, None
    mass = [float(s == world.initial) for s in range(len(env))]
    for _ in range(depth):
        other = [0.]*len(env)
        for start, weight in enumerate(mass):
            for target in env[start]:
                other[target] += weight/world.k
        mass = other

    def gap(a, b):
        diff = sum(x != y for x, y in zip(world.answers[a], world.answers[b]))
        return diff/world.q
    def different(a, b):
        return (gap(a, b)+sum(gap(x, y) for x, y in zip(env[a], env[b]))/world.k)/2

    delta = min(sum(m * different(x, y) for m, x, y in zip(mass, a, b))
                for i, a in enumerate(actual) for b in actual[:i])
    return True, round(delta, 9)
