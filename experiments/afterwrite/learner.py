"""Learn suffix tests on a three-action menu, then lift under exchangeability."""

from dataclasses import dataclass
from functools import cache
from itertools import product


@dataclass(frozen=True)
class Machine:
    tests: tuple
    states: tuple
    transitions: tuple
    queries: int

    def advance(self, current, choice):
        # Run one symbolic copy per possible target, without knowing it.
        return tuple(self.transitions[s][int(x == choice)] for x, s in enumerate(current))

    def answer(self, current):
        return sum(self.states[s][0] << i for i, s in enumerate(current))

    def stream(self, n, actions):
        current = (0,)*n
        for a in actions:
            current = self.advance(current, a)
        return current


def induce(score, horizon=3):
    """An independent sandbox per score. No hidden state or goal argument."""
    ask = cache(score)
    hits = [a for a in range(3) if ask((a,))]
    if len(hits) != 1:
        raise ValueError("the calibration slate must have a unique singleton hit")
    hit, = hits
    others = [a for a in range(3) if a != hit]
    letters = (others[0], hit)
    alphabet = (0, 1)

    def observe(prefix):
        return int(ask(tuple(letters[x] for x in prefix)))

    prefixes = [w for length in range(horizon+1) for w in product(alphabet, repeat=length)]
    tests = [()]

    def row(prefix):
        return tuple(observe(prefix+t) for t in tests)

    # A collision in a successor must produce a currently missing suffix.
    while True:
        reps = {}
        for w in prefixes:
            reps.setdefault(row(w), w)
        delta = None
        for w in prefixes:
            u = reps[row(w)]
            for a in alphabet:
                left, right = row(w+(a,)), row(u+(a,))
                if left != right:
                    delta = (a,)+tests[next(i for i in range(len(tests)) if left[i] != right[i])]
                    break
            if delta:
                break
        if not delta:
            break
        tests.append(delta)
    rows = tuple(reps)
    if any(row(w+(a,)) not in reps for w in reps.values() for a in alphabet):
        raise ValueError("increase the discovery horizon")
    transition = tuple(tuple(rows.index(row(w+(a,))) for a in alphabet)
                       for w in reps.values())
    # Third action checks the assumed exchangeability of non-target values.
    for length in range(horizon+1):
        for trial in product(range(3), repeat=length):
            state = 0
            for a in trial:
                state = transition[state][int(a == hit)]
            if rows[state][0] != int(ask(trial)):
                raise ValueError("unresolved distinction, do not deploy")
    return Machine(tuple(tests), rows, transition, ask.cache_info().misses)
