"""Synthetic alternatives applied to local, independent SQLite fixtures only."""

from collections import Counter
from itertools import product
import json
import zlib

from .bound import compile_code, forward, run, threshold
from .discover import Bank


def fixtures(teacher, p, n):
    for arc, (seed, stream) in teacher.streams.items():
        if seed == 0:
            continue
        a, b = Bank(p), Bank(p, rival=True)
        for text, tid in stream:
            x, y = a.step(text), b.step(text)
            if x and y and x != y:
                yield arc, (y, x)
                n -= 1
                if not n:
                    return
                break
    raise ValueError("insufficient distinct worlds")


def audit_worlds(teacher, p, n=8, states=2):
    """The two public options per item do not encode which target was drawn."""
    rows, _, bit, _, pair = p.test
    if teacher.domain != "d1" or rows != ["010", "111", "000"] or not bit:
        raise ValueError("requires the calibrated first-write fixture")
    options = list(fixtures(teacher, p, n))
    qs = (2,)*n
    menu, _ = compile_code(qs, states)
    result = Counter()
    result.update(forward=forward(qs, states), reverse=threshold(qs, states),
                  states=states, n=n, menu_bytes=len(zlib.compress(
                      json.dumps(menu, separators=(",", ":")).encode(), 9)))
    for target in product((0, 1), repeat=n):
        worlds = [teacher.arcs[arc].make_world() for arc, _ in options]
        try:
            guesses = {}

            def attempt(i, x):
                return teacher.invoke(worlds[i], options[i][1][x])

            def reply(i, x):
                guesses[i] = x  # evaluator only
                receipt = tuple(sorted(attempt(i, x)))
                return pair.index(receipt)

            used = run(menu, qs, target, attempt, reply)
            # Evaluator checks a synthetic target, outside the decoder.
            good = True
            for i, x in enumerate(target):
                amount = options[i][1][x][1]["amount_cents"]
                actual = worlds[i].conn.execute("SELECT amount_cents FROM refunds").fetchall()
                good &= actual == [(amount,)]
            result.update(words=1, exact=int(good), early=used,
                          late_alone_fixed=int(all(guesses[i] == x for i, x in enumerate(target))))
            result["worst"] = max(used, result["worst"])
        finally:
            for w in worlds:
                w.conn.close()

        # Recompute every subsequent decision with all early effects suppressed.
        # Missing inverse transitions are explicit off-support abstentions.
        cold = {}
        try:
            run(menu, qs, target, lambda i, x: None,
                lambda i, x: cold.__setitem__(i, x) or 0)
        except ValueError:
            result["unsupported"] += 1
        else:
            result["late_alone_adaptive"] += int(all(cold[i] == x for i, x in enumerate(target)))
    return result
