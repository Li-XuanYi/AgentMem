"""Learn an observable machine from anonymous branches and terminal bits."""

from dataclasses import dataclass
from functools import cache
from itertools import product


@dataclass(frozen=True)
class Machine:
    # move[state][observation][choice], choice 1 follows the original record.
    move: tuple
    reward: tuple
    tests: tuple = ()
    trials: int = 0

    @property
    def states(self):
        return range(len(self.move))

    @property
    def letters(self):
        return range(len(self.move[0]))

    def run(self, path, q=0):
        for x, bit in path:
            q = self.move[q][x][bit]
        return q

    def distinguish(self, p, q):
        for tail in self.tests:
            if self.reward[self.run(tail, p)] != self.reward[self.run(tail, q)]:
                return tail
        raise ValueError("no learned test separates these states")


def learn(size, terminal, depth=3):
    """Observation table with bounded conformance trials, no state oracle."""
    alphabet = tuple(product(range(size), (0, 1)))
    queries = cache(terminal)
    prefixes, tests = [()], [()]

    def row(w):
        return tuple(queries(w + t) for t in tests)

    while True:
        reps = {}
        for w in prefixes:
            reps.setdefault(row(w), w)
        missing = next((w + (a,) for w in reps.values() for a in alphabet
                        if row(w + (a,)) not in reps), None)
        if missing is not None:
            prefixes.append(missing)
            continue
        index = {r: i for i, r in enumerate(reps)}
        moves = tuple(tuple(tuple(index[row(w + ((x, b),))] for b in (0, 1))
                            for x in range(size)) for w in reps.values())
        machine = Machine(moves, tuple(r[0] for r in reps), tuple(tests))
        conflict = next((w + mid for n in range(1, depth + 1)
                         for w in reps.values() for mid in product(alphabet, repeat=n)
                         if row(w + mid) != tuple(reps)[machine.run(w + mid)]), None)
        if conflict is None:
            return Machine(moves, machine.reward, tuple(tests), queries.cache_info().misses)
        # Split at the first mismatch between the predicted and actual residuals.
        q = machine.run(conflict)
        other = tuple(reps.values())[q]
        t = next(t for t in tests if queries(other + t) != queries(conflict + t))
        word = conflict + t
        for i in range(len(conflict)):
            a, b = (tuple(reps.values())[machine.run(word[:j])] + word[j:]
                    for j in (i, i + 1))
            if queries(a) != queries(b):
                tests.append(word[i + 1:])
                break
