"""Held-out tool permissions under anonymous single-ID events."""

import json
from itertools import permutations
from random import Random

if __package__:
    from .discover import arity, learn
    from .sandbox import Interventions, traces
else:
    from discover import arity, learn
    from sandbox import Interventions, traces


class Permissions:
    """A policy edit toggles delegation to every enabled peer except self."""

    def __init__(self, seed):
        ops = ["toggle", "edit", "audit", "clear", "enabled", "receipt", "gate", "idle"]
        Random(seed).shuffle(ops)
        self.alphabet = tuple(range(len(ops)))
        self.ops = ops

    def run(self, history, start=None):
        state = {} if start is None else start.copy()
        for code, x in history:
            op = self.ops[code]
            if op == "toggle":
                state["enabled", x] = 1 - state.get(("enabled", x), 0)
            elif op == "edit":
                for key in list(state):
                    if key and key[0] == "enabled" and key[1] != x and state[key]:
                        edge = (x, key[1])
                        state[edge] = 1 - state.get(edge, 0)
            elif op == "audit":
                # Refresh the receipts from x, including withdrawals.
                for key in list(state):
                    if key and key[0] in ("receipt", x):
                        y = key[1]
                        state["receipt", y] = state.get((x, y), 0)
            elif op == "clear":
                state["receipt", x] = 0
            elif op in ("enabled", "receipt"):
                state[()] = state.get((op, x), 0)
            elif op == "gate":
                state[()] = state.get((), 0) & state.get(("enabled", x), 0)
        return state


def checkpoint(world, program, ids, layout, rng, length, delay, branches, drops):
    code = world.ops.index
    prefix = [(rng.choice(world.alphabet), rng.choice(ids)) for _ in range(length)]
    prefix.extend((code("idle"), rng.choice(ids)) for _ in range(delay))
    truth = world.run(prefix)
    state = program.start(ids)
    for event in prefix:
        program.step(state, event)

    # Keep one bit per learned field instance. The program and ID list are shared.
    bits = sum(program.value(state, i, keys) << j for j, (i, keys) in enumerate(layout))
    packed = bits.to_bytes((len(layout) + 7) // 8, "little")
    del state, prefix, bits

    def restore(drop):
        restored = program.start(ids)
        for j, key in enumerate(layout):
            if key[0] != drop:
                restored[0][key] = (packed[j // 8] >> (j % 8)) & 1
        return restored

    queries = [((code(op), x),) for op in ("enabled", "receipt") for x in ids]
    queries += [((code("audit"), x), (code("receipt"), y))
                for x in ids for y in ids if x != y]
    suffixes = list(queries)
    for _ in range(branches):
        edits = tuple((rng.choice(world.alphabet), rng.choice(ids))
                      for _ in range(rng.randint(1, 12)))
        suffixes.append(edits + rng.choice(queries))
    expected = [world.run(word, truth).get((), 0) for word in suffixes]

    def errors(drop=None):
        wrong = 0
        for word, answer in zip(suffixes, expected):
            current = restore(drop)
            for event in word:
                program.step(current, event)
            wrong += program.value(current) != answer
        return wrong

    return len(expected), sum(expected), errors(), {i: errors(i) for i in drops}


def evaluate(seed, count, train_n, test_n, length, delay, branches, streams):
    world = Permissions(seed)
    histories = traces(world.alphabet, train_n, count, seed + 1000, length=240)
    batch = Interventions(world, histories, seed + 2000)
    program = learn(world.alphabet, batch)
    ranks = [arity(word) for word in program.tests]
    unary = [i for i, rank in enumerate(ranks) if rank == 1]
    ids = range(test_n)
    layout = [(i, keys) for i, rank in enumerate(ranks) for keys in permutations(ids, rank)]
    rng = Random(seed + 3000)
    scores = [checkpoint(world, program, ids, layout, rng, length, delay, branches, unary)
              for _ in range(streams)]
    totals, positives, errors, control = zip(*scores)
    return dict(seed=seed, arities=ranks, trials=batch.trials, program_bytes=len(program.pack()),
                state_bits=len(layout), state_bytes=(len(layout) + 7) // 8, queries=sum(totals),
                positive=sum(positives), errors=sum(errors), all_correct=not any(errors),
                drop_unary_errors={str(i): sum(c[i] for c in control) for i in unary})


def run(seeds=(0, 1, 2), count=256, train_n=4, test_n=8, length=1024,
        delay=1024, branches=48, streams=2):
    """Calibrate independently per seed, then fork from a longer, larger stream."""
    if not 3 <= train_n < test_n or min(count, length, streams) < 1 or min(delay, branches) < 0:
        raise ValueError("need 3 <= train_n < test_n and valid stream lengths")
    rows = [evaluate(s, count, train_n, test_n, length, delay, branches, streams) for s in seeds]
    if not rows:
        raise ValueError("provide at least one seed")
    return dict(train_n=train_n, test_n=test_n, prefixes=count, length=length,
                delay=delay, branches=branches, streams=streams, runs=rows,
                all_correct=all(r["all_correct"] for r in rows))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
