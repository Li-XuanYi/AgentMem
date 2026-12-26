"""Opaque single-name streams, with a forkable binary-outcome simulator."""

from random import Random


class Workspace:
    """A hierarchy of partial snapshots. Only the evaluator accesses this class."""

    def __init__(self, depth=3, seed=0):
        ops = ["allow", "deny", "read", "intersect", "idle"]
        for i in range(2, depth + 1):
            ops += [("save", i), ("load", i)]
        Random(seed).shuffle(ops)
        self.ops = ops
        self.alphabet = tuple(range(len(ops)))

    def step(self, state, event):
        # The key () holds the final action preference. Missing entries mean 0.
        code, x = event
        op = self.ops[code]
        if op == "idle":
            return
        if op in ("allow", "deny"):
            state[x,] = int(op == "allow")
        elif op == "read":
            state[()] = state.get((x,), 0)
        elif op == "intersect":
            state[()] = state.get((), 0) & state.get((x,), 0)
        else:
            name, depth = op
            if name == "save":
                for key in list(state):
                    if len(key) == depth - 1 and x not in key:
                        state[key + (x,)] = state[key]
            else:
                for key in list(state):
                    if len(key) == depth - 1 and x not in key:
                        state[key] = state.get(key + (x,), 0)

    def run(self, history, start=None):
        state = {} if start is None else start.copy()
        for event in history:
            self.step(state, event)
        return state


def traces(alphabet, n, count, seed, length=320):
    rng = Random(seed)
    return [tuple((rng.choice(alphabet), rng.randrange(n))
                  for _ in range(rng.randrange(length // 2, length + 1)))
            for _ in range(count)]


class Interventions:
    """sign() is the full training interface along with initial() and count.

    Each sampled sign comes from independent fair choices and terminal bits.
    There is no observation of the true best action in the learn() routine.
    """

    def __init__(self, world, histories, seed, repetitions=1, noise=0.0):
        if repetitions < 1 or not repetitions % 2:
            raise ValueError("use a positive odd number of trials")
        states = [world.run(h) for h in histories]
        rng = Random(seed)
        self.count = len(states)
        self.trials = 0
        self.cache = {}

        def experiment(start, suffix):
            final = world.run(suffix, start)
            score = 0
            for _ in range(repetitions):
                action = rng.randrange(2)
                outcome = int(action == final.get((), 0)) ^ int(rng.random() < noise)
                score += (2 * action - 1) * (2 * outcome - 1)
            self.trials += repetitions
            return int(score > 0)

        def sign(word):
            if word not in self.cache:
                self.cache[word] = sum(experiment(s, word) << j for j, s in enumerate(states))
            return self.cache[word]

        self.sign = sign
        self.initial = lambda word: experiment({}, word)
