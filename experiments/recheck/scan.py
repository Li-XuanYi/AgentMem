"""Classify every ordered pair in the frozen bank, without semantic labels."""

from itertools import permutations, product
from json import dumps, loads
from pathlib import Path

from .learn import Policy
from .upgrade import closure, conflict, run, step


def edge_decoder(old, new):
    """Can we always recover the new action with just the last receipt?"""
    reachable = closure([(0, 0), (1, 1)], lambda p: [
        (step(old, p[0], r), step(new, p[1], r)) for r in (0, 1)])
    answer = {}
    for x, y in sorted(reachable):
        for r in (0, 1):
            key = step(old, x, r), r
            out = new.read(step(new, y, r))
            if answer.setdefault(key, out) != out:
                return None
    return [[x, r, v] for (x, r), v in sorted(answer.items())]


def single_change(old, new, limit=3):
    """Certificate for every k >= 1 on k repeated blocks.

    A reference enters with cue u. An alternative can enter with another
    cue v, and may change a single receipt in any one block. All choices
    must yield the same old state but a different new decision.
    """
    def advance(pair, w):
        x, y = pair
        return run(old, x, w), run(new, y, w)

    for size in range(1, limit + 1):
        for w in product(range(2), repeat=size):
            for j in range(size):
                alt = w[:j] + (w[j] ^ 1,) + w[j+1:]
                for u, v in product(range(2), repeat=2):
                    def common(pair):
                        return [(advance(pair[0], w), advance(pair[1], w))]

                    prefixes = closure([((u, u), (v, v))], common)
                    forks = [(advance(l, w), advance(r, alt)) for l, r in prefixes]
                    if all(i == j2 and new.read(x) != new.read(y)
                           for (i, x), (j2, y) in closure(forks, common)):
                        return [u, v, w, alt]
    return None


def classify(old, new):
    lost = conflict(old, new)
    if lost is not None:
        return "lost", lost
    read = edge_decoder(old, new)
    if read is not None:
        return "at_most_one", read
    witness = single_change(old, new)
    if witness is not None:
        return "linear", witness
    return "unresolved", None


def scan(row):
    bank = [Policy(**p) for p in row["program"]["policies"]]
    return dict(seed=row["seed"], pairs=[
        [i, j, *classify(bank[i], bank[j])] for i, j in permutations(range(len(bank)), 2)])


if __name__ == "__main__":
    data = loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    print(dumps([scan(row) for row in data]))
