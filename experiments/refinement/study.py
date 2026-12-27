"""Randomized writer pilot. Only sums, squared sums and counts reach the learner."""
from functools import lru_cache
from itertools import product
import json
from math import sqrt
from random import Random

from .lift import compile_effect, kernel, F, multiply


def sign(mask, word):
    return (-1)**((mask & word).bit_count())


def marginal(m, p, t):
    return (1 + (m-1)*((m*p-1)/(m-1))**t)/m


def emit(cut, rng):
    z, q, pos, neg = cut
    u = rng.random()
    return pos if u < z else (neg if u < q else 0.0)


def carrier(mask, word, a, d, block, m, stay):
    """Integrate idle transitions analytically. Only the evaluation harness
    may access word or assignment. No hidden trajectory is logged.
    """
    T = d * block
    last = max(1, mask.bit_length()*block)
    gain = stay**T
    q = marginal(m, stay, T)
    pool = marginal(m, stay, last-1) * stay**(T-last+1)
    z = (pool + a*sign(mask, word)*gain)/2
    return z, q, (2-pool/q)/gain, -pool/(gain*q)


def advance(lift, word, a, block, m, stay):
    """Integrate public transitions in every gap. A path leaving the split
    loses its hidden contrast; all re-entries are uniform.
    """
    row = [float(a == 1), float(a == -1)] + [0.0]*(m-1)
    for t, pair in enumerate(lift.steps):
        q0 = marginal(m, stay, t*block)
        q1 = marginal(m, stay, (t+1)*block - 1)
        width = lift.ranks[t]+1
        parts = [q1/width + stay**(block-1)*(x-q0/width) for x in row[:width]]
        public = [(1-q1)/(m-1)]*(m-1)
        row = multiply(parts+public, pair[(word >> t) & 1])
    q = row[0]+row[1]
    scale = stay**(-(block-1)*len(lift.steps))
    return row[0], q, float(lift.decoder[0])*scale, float(lift.decoder[1])*scale


def learn(moments):
    # The pilot words are uniform. Invert the measured treatment moments.
    return tuple(1 if sum(sign(j, w)*mu for j, mu in enumerate(moments)) >= 0
                 else -1 for w in range(len(moments)))


def pilot(seed=0, block=1024, size=12000, confirm=120000, d=4):
    """The evaluator chooses a hidden interaction. The pilot has no state labels."""
    rng = Random(seed)
    m, stay = 6, 0.9998
    count = 1 << d
    left, right = rng.sample(range(d), 2)
    modifier = rng.randrange(count)
    truth = [sign(modifier, x)*(-1)**(((x >> left) & (x >> right)) & 1)
             for x in range(count)]

    def task():
        a = rng.choice((-1, 1))
        x = rng.randrange(count)
        # A is a writer assignment, not the final action. X is exogenous.
        mean = .15*sign(1, x) + .5*a*truth[x]
        y = 1 if rng.random() < (1+mean)/2 else -1
        return a, x, y

    @lru_cache(None)
    def cut(j, x, a):
        return carrier(j, x, a, d, block, m, stay)

    moments = []
    for j in range(count):
        total = 0
        for _ in range(size):
            a, x, y = task()
            total += emit(cut(j, x, a), rng)*y
        moments.append(total/size)
    proposed = learn(moments)
    # The decomposition uses lexicographic word order, with the first cue
    # leading. Register bits use chronological order starting from bit 0.
    values = [proposed[sum(x << i for i, x in enumerate(xs))]
              for xs in product((0, 1), repeat=d)]
    lift = compile_effect(values, kernel(m, F(4999, 5000)))
    final = {(x, a): advance(lift, x, a, block, m, stay)
             for x in range(count) for a in (-1, 1)}
    exact_error = max(abs(z*up+(q-z)*dn - a*proposed[x])
                      for (x, a), (z, q, up, dn) in final.items())
    assert exact_error < 1e-9

    sums = [0.0] * 3
    squares = [0.0] * 3
    for _ in range(confirm):
        a, x, y = task()
        # The direct control has the additional assignment + context.
        values = [emit(final[x, a], rng)*y, a*proposed[x]*y, a*y]
        for i, v in enumerate(values):
            sums[i] += v
            squares[i] += v*v
    def score(i):
        mean = sums[i]/confirm
        return [round(mean, 6), round(sqrt((squares[i]/confirm-mean**2)/confirm), 6)]
    return dict(seed=seed, length=block*d, pilots=size*count, held_out=confirm,
                true_table=truth, learned_table=proposed, ranks=lift.ranks,
                public_states=m, refined_states=m+max(lift.ranks),
                expected_signed_value=.5*sum(t*h for t, h in zip(truth, proposed))/count,
                compiled=score(0), direct=score(1), unmodified=score(2),
                expected_unmodified=.5*sum(truth)/count)


def run():
    return dict(pilots=[pilot(i) for i in range(5)],
                units="mean and standard error, half the context-weighted treatment effect")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
