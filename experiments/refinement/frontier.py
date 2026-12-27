"""Exact checks of timing and late-address queries. No sampled trajectories."""

from fractions import Fraction as F
from itertools import product
import json

from .lift import kernel, plan
from .loans import compile_lease, late_address, schedule


def address_check(d, block):
    """Enumerate all messages delivered on an uninterrupted private path.

    Embed a randomized block selection into an addressed-sign automaton.
    If the path is lost, use the extra null state. All state counts in the
    report are at the cut right before the address is revealed.
    """
    info = late_address(d, block)
    groups = d // block
    messages = set()
    for data in product((-1, 1), repeat=d):
        for a in (-1, 1):
            for idx in range(d):
                scores = []
                for group in range(groups):
                    start = group * block
                    message = tuple(a*b for b in data[start:start+block])
                    messages.add((group, message))
                    scores.append(groups*message[idx-start] if start <= idx < start+block else 0)
                assert sum(scores) == a*data[idx]*groups
                assert sum(x*x for x in scores) == groups**2
    assert len(messages) == info["block_extras"]
    return info


def experiment():
    chain = [kernel(3, F(1, 3))]*8
    early = compile_lease(chain, 8, {1, 2, 3})
    near = compile_lease(chain, 8, {5, 6, 7})
    permanent = compile_lease(chain, 8, range(1, 8))
    jobs = [(0, chain, 6, 1), (2, chain, 7, 3), (3, chain, 8, 1)]
    saving, offers = schedule(jobs)
    initial = sum(w*plan(k, last).moment for _, k, last, w in jobs)
    return dict(early=float(early.moment), near=float(near.moment),
                loan_all_interior=float(permanent.moment),
                third_at_terminal_with_survival=float(3**8), direct_signed=1,
                baseline_weighted=float(initial), scheduled=float(initial-saving),
                leases=[(o.task, o.start, o.end) for o in offers],
                address=[address_check(8, b) for b in (1, 2, 4, 8)])


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
