"""Recover cyclic controllers, then evaluate for arbitrary execution lengths."""
import json
import numpy as np

from agentmem.loops import discover


class Stream:
    def __init__(self, moves, effect, rng, n, *, independent=False, tail=4):
        self.moves, self.effect = np.asarray(moves), np.asarray(effect)
        self.rng, self.n, self.independent, self.tail = rng, n, independent, tail
        self.count = self.hits = self.unequal = self.max_prefix = 0
        self.gain = []

    def coin(self, n):
        return self.rng.integers(2, size=n, dtype=np.int8)

    def prefix(self, a, b, switches, n):
        lag = len(b.writer) - len(a.writer)
        x = y = i = j = np.zeros(n, dtype=int)
        for t, right in enumerate(b.writer):
            bit = self.coin(n)
            if t >= lag:
                left = a.writer[t-lag]
                if switches is None:
                    other = bit
                elif self.independent:
                    other = self.coin(n)
                else:
                    other = bit ^ np.asarray(switches[t])[i, j]
                x = self.moves[x, other]
                i = np.asarray(left)[i, other]
            y = self.moves[y, bit]
            j = np.asarray(right)[j, bit]
        return x, y, (i == a.target) & (j == b.target)

    def reward(self, state, action):
        mu = self.effect[state] * action
        return 2 * (self.rng.random(len(state)) < (mu+1)/2).astype(int) - 1

    def distance(self, probe):
        a, b = probe.left, probe.right
        self.count += self.n
        self.unequal += int(len(a.writer) != len(b.writer))
        self.max_prefix = max(self.max_prefix, len(b.writer))
        self.gain.append(probe.cross / (a.mass*b.mass))
        rates = np.array(probe.schedule())
        if self.independent:
            rates[2] *= self.gain[-1]
            rates /= rates.sum()
        sizes = self.rng.multinomial(self.n, rates)
        # Only the signed eligibility and the receipt pairing survive.
        signed = []
        for n, (u, v, switches) in zip(sizes, [(a, a, None), (b, b, None),
                                               (a, b, probe.switches)], strict=True):
            x, y, hit = self.prefix(u, v, switches, n)
            remaining = self.rng.integers(0, self.tail+1, size=n)
            for step in range(self.tail):
                bit = self.coin(n)
                x = np.where(remaining > step, self.moves[x, bit], x)
                y = np.where(remaining > step, self.moves[y, bit], y)
            polarity = 2*self.coin(n)-1
            act = 2*self.coin(n)-1
            alt = act * polarity * (1 if switches is None else -1)
            r, s = self.reward(x, act), self.reward(y, alt)
            signed.append((r*s*polarity)[hit])
        paid = np.concatenate(signed)
        if not len(paid):
            raise OverflowError("no receipt")
        self.hits += len(paid)
        return 4 * float(paid.mean())

    def calibrate(self, c):
        self.count += self.n
        x, y, keep = self.prefix(c, c, None, self.n)
        a = 2*self.coin(self.n)-1
        b = np.where(keep, a, 2*self.coin(self.n)-1)
        reward = self.reward(x, b)
        self.reward(y, a)
        return float((reward * a).mean()/c.mass)


def certify(moves, effect, proposed):
    """Return a shortest counterexample or prove equality by product reachability."""
    pending = [(0, 0, ())]
    seen = set()
    for i, j, word in pending:
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if np.sign(effect[i]) != np.sign(proposed.effects[j]):
            return list(word)
        for bit in (0, 1):
            pending.append((moves[i][bit], proposed.moves[j][bit], word+(bit,)))
    return None


def truth():
    # Two different pairs of states have identical immediate decisions.
    return ((0, 1), (2, 0), (3, 1), (1, 3)), (.8, .8, -.8, -.8)


def gaps(moves, effect, tail):
    g = np.asarray(effect)
    a, b = np.asarray(moves).T
    D = (g[:, None]-g[None, :])**2
    all_d = D.copy()
    for _ in range(tail):
        D = (D[np.ix_(a, a)] + D[np.ix_(b, b)]) / 2
        all_d += D
    return (all_d/(1+tail))[np.triu_indices(len(g), 1)]


def run(seed, n, independent, tail):
    moves, effect = truth()
    lab = Stream(moves, effect, np.random.default_rng(seed), n,
                 independent=independent, tail=tail)
    out = dict(seed=seed, pairs=n, independent=independent, tail=tail,
               min_gap=float(gaps(moves, effect, tail).min()))
    try:
        m = discover(lab.distance, lab.calibrate, gap=.64, capacity=6)
        witness = certify(moves, effect, m)
        held = np.random.default_rng(730+seed).integers(2, size=65536)
        state = 0
        for bit in held:
            state = moves[state][bit]
        out.update(moves=m.moves, all_lengths=witness is None, witness=witness,
                   long_ok=bool(m.run(held) == np.sign(effect[state])))
    except OverflowError:
        out.update(moves=None, all_lengths=False, witness="capacity or no hit",
                   long_ok=None)
    return dict(out, attempted=lab.count, hits=lab.hits, unequal=lab.unequal,
                max_prefix=lab.max_prefix, mean_gain=float(np.mean(lab.gain)))


if __name__ == "__main__":
    print(json.dumps([run(seed, n, mode, tail)
                      for seed in range(32)
                      for n, mode, tail in [(2048, False, 4), (2048, True, 4),
                                            (16384, False, 4), (16384, True, 4),
                                            (16384, False, 0)]], indent=1))
