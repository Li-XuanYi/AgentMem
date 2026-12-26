"""Reproducible diagnostics. Run python -m experiments.invention.study."""

from collections import Counter
import json
from random import Random

from .discover import arity, rename
from .effects import histories
from .pulse import induce
from .sandbox import Workspace
from .transfer import run as transfer


def stress(world, program, pulses, seed, pairs=6, length=2048, n=8):
    """One hidden write, long intervening stream, then a late read on new IDs."""
    rng = Random(seed + 4200)
    names = tuple(range(100, 100 + n))
    code = world.ops.index
    depth = len(pulses)
    total = Counter()
    plans = {}
    for _ in range(pairs):
        keys = rng.sample(names, depth + 1)
        target = tuple(keys[:-1])
        alt = tuple(keys[1:])
        probe = rename(pulses[-1].read, target)
        other = rename(pulses[-1].read, alt)
        capture = (code(("save", depth)), target[-1])
        # Never touch this snapshot, or restore any snapshot at this depth.
        allowed = [(op, x) for op in world.alphabet for x in names
                   if world.ops[op] != ("load", depth) and (op, x) != capture]
        tail = tuple(rng.choice(allowed) for _ in range(length))
        lower = None
        for bit in (0, 1):
            start = rename(pulses[-1].write, target) if bit else (
                ((code("idle"), target[0]),) * len(pulses[-1].write))
            stream = start + tail
            oracle = world.run(stream)
            truth = world.run(probe, oracle).get((), 0)
            assert bit == truth
            state = program.start(names)
            for j, event in enumerate(stream, 1):
                program.step(state, event, plans=plans)
                if (len(stream) - j) % 128 == 0:
                    state = program.restore(program.dump(state))
                    total["round_trips"] += 1
            total["checkpoint_bytes"] = len(program.dump(state))
            current = program.restore(program.dump(state))
            for event in probe:
                program.step(current, event, plans=plans)
            chosen = program.value(current)
            # Remove only the memory assignment at the initial capture, not
            # the environment event. Here that yields the blank-start arm.
            muted = program.start(names)
            for event in start:
                program.step(muted, event, disable=(capture[0], depth, depth - 1),
                             plans=plans)
            for event in tail + probe:
                program.step(muted, event, plans=plans)
            control = program.value(muted)
            total["trials"] += 1
            total["correct"] += int(chosen == truth)
            total["without_capture"] += int(control == truth)
            # A random terminal action supplies paired write-credit feedback.
            action = rng.randrange(2)
            reward = int(action == truth)
            total["signed_gain_sum"] += (chosen - control) * (2 * action - 1) * (2 * reward - 1)

            # Projection at upgrade is assumed exact. New schema, no replay.
            for k in state[0]:
                if k[0] == depth:
                    state[0][k] = None
            partial = program.dump(state)
            total["partial_bytes"] = len(partial)
            if lower is not None:
                assert partial == lower
                total["identical_old_pairs"] += 1
            lower = partial
            snapshot = program.restore(partial)
            # Independent and redundant reads. Both contrasts have identical
            # all-zero and all-one endpoint differences (zero).
            y_alt = world.run(other, oracle).get((), 0)
            for name, a, b, receipts, expected in (
                ("ambiguous", probe, other, (), {-1, 0, 1}),
                ("same_effect", probe, ((code("idle"), keys[0]),) + probe, (), {0}),
                ("partial", probe, other, ((probe, bit),), {bit, bit - 1}),
                ("resolved", probe, other, ((probe, bit), (other, y_alt)), {bit - y_alt}),
            ):
                proofs = histories(program, pulses, snapshot, a, b, receipts)
                assert set(proofs) == expected
                total[name] += 1
                for d, prefix in proofs.items():
                    substitute = world.run(prefix)
                    assert all(substitute.get(ids, 0) == v for (_, ids), v in state[0].items()
                               if v is not None)
                    def answer(word):
                        return world.run(word, substitute).get((), 0)
                    assert all(answer(w) == y for w, y in receipts)
                    assert answer(a) - answer(b) == d
                    total["verified_substitutes"] += 1
    return dict(total)


def run():
    rows = []
    for d in (1, 2, 3, 4):
        for s in (0, 1, 2):
            world = Workspace(d, s)
            g, p, costs = induce(world, s)
            row = dict(depth=d, seed=s, learned=[arity(w) for w in g.tests],
                       program_bytes=len(g.pack()), **costs)
            if d == 3:
                row["late"] = stress(world, g, p, s)
            rows.append(row)
    noise = []
    for repeats in (1, 15, 41):
        for s in range(3):
            try:
                g, p, costs = induce(Workspace(3, s), s, repetitions=repeats, noise=0.1)
                noise.append([repeats, s, "matched" if g.pack() == induce(Workspace(3, s), s)[0].pack()
                              else "changed"])
            except ValueError as err:
                noise.append([repeats, s, str(err)])
    return dict(snapshot=rows, noisy=noise, permissions=transfer())


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
