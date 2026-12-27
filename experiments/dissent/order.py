"""Grow reset rules after unordered hypotheses have contradicted themselves.

Inputs to induction are last-occurrence summaries and delayed action receipts.
Only the sandbox adapter knows what the event numbers do.
"""

from collections import ChainMap, Counter, deque
from dataclasses import dataclass
from itertools import combinations
from random import Random

from .bench import compact


def stamp(order, token):
    return tuple(x for x in order if x != token)+(token,)


@dataclass(frozen=True, order=True)
class Rule:
    trigger: int
    blocks: tuple
    choice: int

    def active(self, history):
        for t in reversed(history):
            if t == self.trigger:
                return True
            if t in self.blocks:
                return False
        return False


class Machine:
    def __init__(self, rules):
        self.rules = tuple(rules)
        self.width = (len(rules)+7)//8

    def advance(self, state, token):
        for i, r in enumerate(self.rules):
            if token == r.trigger:
                state |= 1 << i
            elif token in r.blocks:
                state &= ~(1 << i)
        return state

    def read(self, state):
        return self.rules[(state & -state).bit_length()-1].choice if state else None

    def run(self, events, interval=0):
        state = 0
        for i, token in enumerate(events, 1):
            state = self.advance(state, token)
            if interval and i % interval == 0:
                state = int.from_bytes(state.to_bytes(self.width, "little"), "little")
        return self.read(state)

    def pack(self):
        return compact([(r.trigger, r.blocks, r.choice) for r in self.rules])


def minimum_blockers(edges):
    """All minimum transversals of a small family, or none for an empty edge."""
    if not edges:
        return [()]
    if not all(edges):
        return []
    forced = set().union(*(e for e in edges if len(e) == 1))
    todo = [e for e in edges if not forced.intersection(e)]
    rest = sorted(set().union(*todo))
    for n in range(len(rest)+1):
        found = [tuple(sorted(forced.union(s))) for s in combinations(rest, n)
                 if all(e.intersection(s) for e in todo)]
        if found:
            return found
    raise AssertionError("unreachable")


def propose(records, token, n_actions):
    """A contradiction at the end cannot be fixed by a subsequent reset."""
    relevant = [(frozenset(h[h.index(token)+1:]), a, y, n)
                for (h, a, y), n in records.items() if token in h]
    if not relevant:
        return []
    options = []
    for choice in range(n_actions):
        bad = {tail for tail, a, y, _ in relevant if (a == choice) != y}
        for mask in minimum_blockers(bad):
            hits = sum(n for tail, a, y, n in relevant
                       if y and a == choice and not tail.intersection(mask))
            if hits:
                options.append((hits, Rule(token, mask, choice)))
    return options


def induce(records, n_actions, threshold=3):
    remaining = dict(records)
    program, audit = [], []
    while remaining:
        alphabet = sorted({t for h, _, _ in remaining for t in h})
        rules = []
        for token in alphabet:
            options = propose(remaining, token, n_actions)
            if options:
                hits, rule = min(options, key=lambda x: (-x[0], len(x[1].blocks), x[1]))
                if hits >= threshold:
                    rules.append(rule)
        if not rules:
            break
        # Jointly agreeing with the receipt of an unplayed action can be
        # ambiguous. Prefer higher observed support, then a deterministic tie.
        def support(r):
            return sum(n for (h, _, y), n in remaining.items() if y and r.active(h))

        rules.sort(key=lambda r: (-support(r), r))
        before = sum(remaining.values())
        remaining = {trial: n for trial, n in remaining.items()
                     if not any(r.active(trial[0]) for r in rules)}
        audit.append([len(rules), before-sum(remaining.values())])
        program.extend(rules)
    return Machine(program), audit, sum(remaining.values())


def witness(left, right, alphabet, starts=None):
    """Shortest generated continuation with two distinct, determinate actions."""
    queue = deque([(0, 0, ())] if starts is None else
                  [(left.advance(0, t), right.advance(0, t), (t,)) for t in starts])
    visited = {(a, b) for a, b, _ in queue}
    while queue:
        a, b, prefix = queue.popleft()
        if a and b and left.read(a) != right.read(b):
            return prefix, left.read(a), right.read(b)
        for t in alphabet:
            pair = left.advance(a, t), right.advance(b, t)
            if pair not in visited:
                queue.append((*pair, prefix+(t,)))
                visited.add(pair)
    return None


def ablate(machine):
    for i, r in enumerate(machine.rules):
        for t in r.blocks:
            weak = Rule(r.trigger, tuple(x for x in r.blocks if x != t), r.choice)
            yield i, t, Machine(machine.rules[:i]+(weak,)+machine.rules[i+1:])


class World:
    """Native Python layered lookups. The adapter alone interprets tokens."""
    def __init__(self, seed, depth, choices):
        self.choices, self.depth = choices, depth
        ops = [(layer, v) for layer in range(depth) for v in range(choices)]
        ops.extend((layer, None) for layer in range(depth-1))
        ops.append((None, None))
        Random(seed).shuffle(ops)
        self.ops = ops
        self.alphabet = range(len(ops))
        self.bases = [i for i, (layer, _) in enumerate(ops) if layer == depth-1]

    def oracle(self, stream):
        state = ChainMap(*({} for _ in range(self.depth)))
        for token in stream:
            layer, value = self.ops[token]
            if layer is not None:
                if value is None:
                    state.maps[layer].pop("key", None)
                else:
                    state.maps[layer]["key"] = value
        return state.get("key")

    def receipt(self, stream, choice):
        return int(self.oracle(stream) == choice)


def collect(world, rng, count):
    table, seen = Counter(), {}
    for _ in range(count):
        job = [rng.choice(world.bases)]
        job.extend(rng.choices(world.alphabet, k=rng.randrange(1, 8)))
        action = rng.randrange(world.choices)
        history = ()
        for token in job:
            history = stamp(history, token)
        # One outcome after compression. No reference action enters the table.
        bit = world.receipt(job, action)
        table[history, action, bit] += 1
        for t in history:
            old = seen.get(t, (1 << world.choices)-1)
            seen[t] = old & ((1 << action) if bit else ~(1 << action))
    return table, sum(not v for v in seen.values())
