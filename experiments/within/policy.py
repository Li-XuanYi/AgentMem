"""Storage released by spending same-task feedback on actual merge requests.

A deliberately structured posterior, separate from full unknown tensor discovery.
The latent selector is never given to a scheduler or a live memory.
"""

import argparse
import json
from itertools import permutations
from pathlib import Path
from random import Random

from .design import Atom, Equations, bit, bits, synthesize
from .study import credit, task


def law_of(k, d, mask):
    """Compile disjoint products of letter parities as ordered subsequences."""
    law = 0
    for block in bits(mask):
        for letters in permutations(range(d*block, d*(block+1))):
            law |= 1 << sum(x*k**i for i, x in enumerate(letters))
    return law


def selected(secret, m):
    return sum(1 << (2*i+((secret >> i) & 1)) for i in range(m))


def intervention(m, d, observable, side=1):
    # One vector-valued unit for each role. Its physical implementation is
    # a short sequence of distinct ordinary letters, never a reset request.
    factors = []
    for role in range(d):
        letters = tuple((2*i+side)*d+role for i in bits(observable))
        factors.append(Atom(1, sum(1 << x for x in letters), letters))
    return synthesize(2*m*d, factors)


def merge_requests(eq, m):
    """Two prefixes differing on a letter can merge iff its block is disabled."""
    demanded = []
    for i in range(m):
        remaining, _ = eq.reduce(1 << i)
        if remaining:
            demanded.append(1 << i)
    return demanded


def keep(eq, m, d):
    out = []
    for i in range(m):
        rem, label = eq.reduce(1 << i)
        for b in (0, 1):
            if rem or b == label:
                out.extend(range((2*i+b)*d, (2*i+b+1)*d))
    return out


def thin(old, new, state):
    return sum(((state >> old.index(x)) & 1) << i for i, x in enumerate(new))


def advance(active, state, letters):
    positions = {x: 1 << j for j, x in enumerate(active)}
    for e in letters:
        state ^= positions.get(e, 0)
    return state


def decide(active, state, secret, m, d):
    return sum(all((state >> active.index(b*d+j)) & 1 for j in range(d))
               for b in bits(selected(secret, m))) % 2


def trial(m, d, seed, joint, length=2048):
    rng = Random(seed)
    secret = rng.randrange(1 << m)
    k = 2*m*d
    law = law_of(k, d, selected(secret, m))
    eq = Equations()
    active = keep(eq, m, d)
    sizes, events, responses = [len(active)], 0, 0
    trajectory = [rng.randrange(k) for _ in range(length)]
    state = 0
    for i in range(m):
        chunk = trajectory[i*length//m:(i+1)*length//m]
        state = advance(active, state, chunk)
        # Both schedules get one independent equation per task.
        if joint:
            row = (3 << i) if i+1 < m else 1
        else:
            row = merge_requests(eq, m)[0]
        test = intervention(m, d, row)
        obs = task(k, d, law, test, rng)
        response = credit(obs)
        assert response == bit(secret, row)
        responses += len(obs)
        events += test.events
        eq.add(row, response)
        new = keep(eq, m, d)
        state = thin(active, new, state)
        active = new
        sizes.append(len(active))
        # Evaluator-only replay. New updates never read trajectory prefixes.
        assert state == advance(active, 0, trajectory[:(i+1)*length//m])
    learned = eq.solution()
    assert learned == secret
    reference = advance(list(range(k)), 0, trajectory)
    assert decide(active, state, learned, m, d) == decide(list(range(k)), reference, secret, m, d)
    return dict(active_bits=sizes, events=events, decisions=responses,
                jobs=len(eq.pivots), length=length)


def study():
    out = []
    for m, d in ((4, 2), (8, 3), (4, 4)):
        record = dict(pairs=m, order=d, runs=16)
        for joint in (False, True):
            results = [trial(m, d, 28000+i, joint) for i in range(record["runs"])]
            assert all(x == results[0] for x in results)
            record["joint" if joint else "merge"] = results[0]
        out.append(record)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    text = json.dumps(study(), indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(text, encoding="utf-8")
    print(text, end="")
