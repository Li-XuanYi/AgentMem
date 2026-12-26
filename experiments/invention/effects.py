"""Partial identification after an information-losing checkpoint.

Only for a program whose tests can be assigned freely. A successful finite
calibration alone does not imply this condition. It holds in Workspace by
the nested overwrite construction. A clause is False (constant zero) or
a frozen set of unknown addresses whose conjunction produces the answer.
"""

from itertools import product
from .pulse import realize


def expression(program, snapshot, suffix):
    """Compile a late question over a shared set of missing pre-upgrade bits."""
    cells = {}
    for k in program.layout(snapshot[1]):
        v = program.value(snapshot, *k)
        cells[k] = frozenset([k]) if v is None else (frozenset() if v else False)
    for event in suffix:
        new = {}
        for dst, code, inputs in program.plan(snapshot[1], event):
            if code not in (0, 15, 12, 8):
                raise ValueError("outside conjunction fragment")
            values = [cells[key] for key in inputs]
            new[dst] = (False if code == 0 or False in values
                        else frozenset().union(*values))
        cells.update(new)
    return cells[0, ()]


def identify(first, second, evidence=()):
    """Exact possible differences f-g and one minimal-support witness per value.

    Evidence consists of (expression, observed bit) pairs. Inconsistent evidence
    yields an empty map. The same missing bits feed both branches.
    """
    witnesses = {}
    for x, y in product((0, 1), repeat=2):
        constraints = [*evidence, (first, x), (second, y)]
        if any(expr is False and bit for expr, bit in constraints):
            continue
        required = frozenset().union(*(expr for expr, bit in constraints if bit))
        if any(expr is not False and not bit and expr <= required
               for expr, bit in constraints):
            continue
        if x - y not in witnesses or len(required) < len(witnesses[x - y]):
            witnesses[x - y] = required
    return witnesses


def histories(program, pulses, snapshot, actual, alternative, receipts=()):
    """Return substitute histories, not reconstructions of the discarded log."""
    f, g = (expression(program, snapshot, w) for w in (actual, alternative))
    evidence = [(expression(program, snapshot, w), v) for w, v in receipts]
    known = {ids for i, ids in program.layout(snapshot[1])
             if program.value(snapshot, i, ids) == 1}
    return {d: realize(pulses, known | {ids for _, ids in positives})
            for d, positives in identify(f, g, evidence).items()}
