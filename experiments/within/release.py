"""Compile a proposed merge into credit requests, not a candidate prediction."""

from .compiler import Basis, apply, candidates
from .design import bit, bits, independent
from .study import library


def obligations(controller, left, right):
    """Find a basis of continuations and the equations they impose on the law."""
    queue = [(left ^ right, ())]
    states, rows, selected = {}, {}, []
    for v, path in queue:
        if not independent(states, v):
            continue
        row = apply(controller.outputs, v)
        if independent(rows, row):
            selected.append((row, path))
        for event, mat in enumerate(controller.updates):
            queue.append((apply(mat, v), path+(event,)))
    return selected


def project(test, base, unknown):
    """Return the prediction offset and the coefficients over the remaining laws."""
    return (bit(test.direction, base),
            sum(bit(test.direction, v) << i for i, v in enumerate(unknown)))


def request(controller, eq, left, right, available):
    """Minimum necessary per-task cap, no claim of fewest total jobs."""
    needed = obligations(controller, left, right)
    if not needed:
        return "already", (), ()
    check = Basis()
    for row, _ in needed:
        check.insert(row)
    try:
        check.coordinates(1)
    except ValueError:
        pass
    else:
        return "never", (), ()
    base, unknown = candidates(controller.k, controller.d, eq)
    bank, chosen, offsets = Basis(), [], []
    for test in library(controller.k, controller.d):
        if len(test.fragments) > available:
            break
        offset, prediction = project(test, base, unknown)
        _, new = bank.insert(prediction)
        if not new:
            continue
        chosen.append(test)
        offsets.append(offset)
        try:
            uses = [bank.coordinates(row >> 1) for row, _ in needed]
        except ValueError:
            continue
        active = sorted({j for use in uses for j in bits(use)})
        program = tuple((sum(((u >> j) & 1) << i for i, j in enumerate(active)),
                         (row & 1) ^ (sum(offsets[j] for j in bits(u)) % 2), path)
                        for (row, path), u in zip(needed, uses))
        return "measure", tuple(chosen[j] for j in active), program
    return "insufficient", (), ()


def mismatch(program, replies):
    """Return one falsifying continuation or None for universally safe merging."""
    packed = sum(value << i for i, value in enumerate(replies))
    return next((path for mask, target, path in program if bit(packed, mask) != target), None)
