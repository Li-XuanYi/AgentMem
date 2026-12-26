"""Memory credit under a hard cap on live jumps. No history or rank array."""
import json
from collections import Counter
from itertools import permutations
from math import ceil, comb
from random import Random
from credit_path import Path


def hypergeom(total, left, seen, rng):
    """Count previously used ranks in a child by exact deferred sampling."""
    # Reference implementation: a scalar urn draw. No set/array of past ranks.
    if seen == total or left == 0:
        return left
    if seen == 0:
        return 0
    if seen > total//2:
        return left - hypergeom(total, left, total-seen, rng)
    hits = 0
    for n in range(total, total-seen, -1):
        hits += rng.randrange(n) < left - hits
    return hits


class CapPath:
    def __init__(self, initial, horizon, cap, rng):
        if cap < 1 or horizon < 1:
            raise ValueError("positive cap and stream bound required")
        self.k = cap
        self.blocks = self.root = ceil(horizon / cap)
        self.left = self.right = self.seen = self.t = 0
        self.path = Path(initial)
        self.rng = rng
        self.full = initial
        self.offset = 0
        self.peak, self.bisects = 0, 0

    def add(self, transform, tag, tag_at=None):
        """A tag is a unique event key or a key and its small feature vector."""
        if self.t >= self.root*self.k:
            raise ValueError("declared rank horizon exceeded")
        self.t += 1
        self.full = transform(self.full)
        width = self.blocks*self.k
        # At all times only L/R remaining counts and the live interval are needed.
        inside = width - self.seen
        draw = self.rng.randrange(self.left + inside + self.right)
        if draw < self.left:
            self.left -= 1
            self.path.apply(transform)  # rank earlier than every monitored threshold
        elif draw >= self.left+inside:
            self.right -= 1             # rank later than every monitored threshold
        else:
            pos = self.rng.randrange(self.seen + 1)
            self.seen += 1
            if tag_at is not None:
                # State at the introducing threshold, before executing the edit.
                idx = sum(c < pos for c in self.path.cuts)
                tag = tag_at(self.path.states[idx])
            self.path.cuts = [c+(c >= pos) for c in self.path.cuts]
            self.path.apply(transform, pos, tag)
            while len(self.path.cuts) > self.k:
                self.split()
        assert self.left + self.right + self.blocks*self.k-self.seen == self.root*self.k-self.t
        self.peak = max(self.peak, len(self.path.cuts))
        assert len(self.path.cuts) <= self.k

    def split(self):
        a = self.blocks//2
        assert a > 0
        count = hypergeom(self.blocks*self.k, a*self.k, self.seen, self.rng)
        mid = sum(p < count for p in self.path.cuts)
        self.bisects += 1
        if self.rng.randrange(self.blocks) < a:
            self.right += (self.blocks-a)*self.k - (self.seen-count)
            self.seen = count
            self.blocks = a
            self.path.cuts = self.path.cuts[:mid]
            self.path.tags = self.path.tags[:mid]
            self.path.states = self.path.states[:mid+1]
        else:
            self.left += a*self.k - count
            self.offset += a*self.k
            self.seen -= count
            self.blocks -= a
            self.path.cuts = [p-count for p in self.path.cuts[mid:]]
            self.path.tags = self.path.tags[mid:]
            self.path.states = self.path.states[mid:]

    def credit(self, score):
        return {k: v*self.root/self.blocks for k,v in self.path.credit(score).items()}


def check():
    ops = [lambda s: 1-s, lambda s: 1-s, lambda s: 0,
           lambda s: 1-s, lambda s: 1-s, lambda s: 1-s]
    n = len(ops)
    exact = [Counter() for _ in ops]
    for order in permutations(range(n)):
        tracker = Path(0)
        for t, edit in enumerate(ops):
            tracker.apply(edit, order.index(t), t)
            exact[t].update(tracker.credit(int))
    runs, rng = 40000, Random(991204)
    obs = [Counter() for _ in ops]
    for _ in range(runs):
        bank = CapPath(0,n,2,rng)
        full = 0
        for t, edit in enumerate(ops):
            bank.add(edit,t)
            full = edit(full)
            assert bank.full == full
            obs[t].update(bank.credit(int))
    err = max(abs(obs[t][i]/runs-exact[t][i]/720) for t in range(n) for i in range(t+1))
    assert err < .035
    controls = []
    for kind in ("sticky", "set", "flip"):
        T, k = 128, 8
        estimates, sizes, errors = [], [], []
        for _ in range(500):
            bank = CapPath(0,T,k,rng)
            for t in range(T):
                edit = (lambda s:1-s) if kind=="flip" else (lambda s:1) if kind=="sticky" else (lambda s,b=t%2:b)
                bank.add(edit,t)
            c = bank.credit(int)
            square = sum(v*v for v in c.values())
            estimates.append(square)
            sizes.append(bank.root / bank.blocks)
            errors.append((sum(c.values())-bank.full)**2)
        if kind=="flip":
            assert set(estimates)=={T*T/k}
        if kind=="sticky":
            assert set(estimates)=={1}
        controls.append(dict(type=kind, mean_square_norm=sum(estimates)/500,
                             mean_weight=sum(sizes)/500, efficiency_mse=sum(errors)/500))
    return dict(trials=runs, max_credit_error=err, T=T, cap=k, cases=controls)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
