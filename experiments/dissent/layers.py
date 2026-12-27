"""An order-sensitive extension and a separate long-running falsification harness."""

from collections import Counter, deque
import json
from pathlib import Path
from random import Random

from .bench import compact
from .order import Machine, Rule, World, ablate, collect, induce, witness


def equivalence(world, model):
    # The verifier (never the learner) traverses the product with real semantics.
    def backend(prefix):
        state = [None]*world.depth
        for symbol in prefix:
            layer, value = world.ops[symbol]
            if layer is not None:
                state[layer] = value
        return tuple(state)

    queue = deque([(t,) for t in world.bases])
    visited = set()
    while queue:
        prefix = queue.popleft()
        memory = 0
        for t in prefix:
            memory = model.advance(memory, t)
        key = backend(prefix), memory
        if key in visited:
            continue
        visited.add(key)
        if world.oracle(prefix) != model.read(memory):
            return dict(pairs=len(visited), counterexample=list(prefix))
        queue.extend(prefix+(t,) for t in world.alphabet)
    return dict(pairs=len(visited), counterexample=None)


def falsify(world, model):
    counts = Counter()
    example = None
    for i, t, mutant in ablate(model):
        test = witness(model, mutant, world.alphabet, sorted(world.bases))
        counts["deletions"] += 1
        if test is None:
            counts["no_separation"] += 1
            continue
        job, a, b = test
        # The generated test plays the incumbent once. When it succeeds the
        # alternative's distinct choice must fail under deterministic one-hot credit.
        win = world.receipt(job, a)
        counts["trials"] += 1
        counts["supported"] += win
        if example is None:
            example = dict(rule=i, remove=t, test=job, choice=a, other=b, outcome=win)
    return dict(counts=counts, example=example)


def stress(world, model, seed, repeats, length):
    rng = Random(seed)
    by_op = {op: n for n, op in enumerate(world.ops)}
    busy = [n for n, (layer, _) in enumerate(world.ops)
            if layer is None or layer not in (0, world.depth-1)]
    reset = [by_op[layer, None] for layer in range(world.depth-1)]
    no_reset = Machine([Rule(r.trigger, (), r.choice) for r in model.rules])
    scores = Counter()
    for i in range(repeats):
        x, y, z = rng.sample(range(world.choices), k=3)
        first = by_op[world.depth-1, x]
        top = by_op[0, y]
        replacement = by_op[world.depth-1, z]
        middle = [replacement] if i % 2 else []
        stream = [first, top]+middle+rng.choices(busy, k=length-2-len(middle)-len(reset))+reset
        target = world.oracle(stream)
        if target != (z if middle else x) or len(stream) != length:
            raise AssertionError("stress construction")
        scores.update(jobs=1, learner=int(model.run(stream, 37) == target),
                      no_resets=int(no_reset.run(stream, 37) == target),
                      snapshot_before_override=int(x == target),
                      latest_value=int(next(v for _, v in (world.ops[t] for t in reversed(stream))
                                            if v is not None) == target))
    return scores


def experiment(seed, depth, count, repeats=16, length=8192):
    world = World(seed, depth, 3)
    records, dead = collect(world, Random(1000+seed), count)
    model, log, leftover = induce(records, world.choices)
    result = dict(seed=seed, layers=depth, jobs=count, orderless_dead=dead,
                  symbols=len(world.ops), generated=len(model.rules),
                  waves=log, uncovered=leftover, runtime_bytes=model.width,
                  program_bytes=len(model.pack()),
                  credit_table_bytes=len(compact([[*k, v] for k, v in sorted(records.items())])),
                  proof=equivalence(world, model))
    if count == 4000:
        result.update(falsification=falsify(world, model),
                      stress=stress(world, model, seed+400, repeats, length))
        if seed == 11 and depth == 3:
            result["decoded_example"] = dict(adapter=world.ops, program=json.loads(model.pack()))
    return result


def run():
    return [experiment(seed, depth, n) for n in (128, 4000)
            for depth in (3, 4) for seed in (11, 29, 43)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    params = ap.parse_args()
    report = json.dumps(run(), indent=2, sort_keys=True)+"\n"
    if params.save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
