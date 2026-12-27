"""Compile a failed comparison into a portable source-withdrawal experiment.

Selectors are channel names and role indices. They contain no source identifiers.
The label of an example is used only in the caller that constructs the pair.
"""

from collections import deque
from itertools import product
from typing import NamedTuple

from .basis import compact, read


class Step(NamedTuple):
    channel: str
    role: int


class Test(NamedTuple):
    script: tuple
    readout: str


def answer(seq, pair, channel, revoked):
    return read(seq, {channel}, *pair, revoked)


def polarity(event, pair):
    if not event:
        return 0
    return 1 if event.mask & (1 << pair[1]) else -1


def withdraw(event, role, revoked):
    if not event or not 0 <= role < len(event.sources):
        return revoked
    return revoked | {event.sources[role]}


def run(test, seq, pair):
    revoked = frozenset()
    for channel, role in test.script:
        revoked = withdraw(answer(seq, pair, channel, revoked), role, revoked)
    return polarity(answer(seq, pair, test.readout, revoked), pair)


def discover(left, right, limit):
    """Shortest shared word exposing a conflict between oriented comparisons."""
    if limit < 0:
        raise ValueError("negative depth")
    channels = sorted({e.channel for seq, _ in (left, right) for e in seq})
    start = frozenset(), frozenset()
    queue, seen = deque([(start, ())]), {start}
    while queue:
        state, script = queue.popleft()
        for channel in channels:
            hits = [answer(seq, pair, channel, bad)
                    for (seq, pair), bad in zip((left, right), state)]
            if polarity(hits[0], left[1]) != polarity(hits[1], right[1]):
                return Test(script, channel)
            if len(script) == limit:
                continue
            for role in range(max(len(e.sources) if e else 0 for e in hits)):
                nxt = tuple(withdraw(e, role, bad) for e, bad in zip(hits, state))
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, script + (Step(channel, role),)))
    return None


def update(memory, incoming, program, n):
    """Compile the discovered word to a streaming policy for future tasks."""
    channels = {program.readout} | {s.channel for s in program.script}
    return compact([e for seq in (memory, incoming) for e in seq if e.channel in channels],
                   n, len(program.script))


def evaluate_depth(left, right, depth):
    """Independent brute-force check for bounded instances."""
    events = left[0] + right[0]
    channels = sorted({e.channel for e in events})
    alphabet = [Step(c, i) for c in channels for i in range(
        max(len(e.sources) for e in events if e.channel == c))]
    for size in range(depth + 1):
        for script in product(alphabet, repeat=size):
            for ch in channels:
                test = Test(script, ch)
                if run(test, *left) != run(test, *right):
                    return size
    return None
