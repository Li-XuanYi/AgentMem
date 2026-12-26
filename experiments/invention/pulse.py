"""Find an access word and a test by hiding a pulse from all current tests.

Only query(word) -> terminal preference is used. This search covers systems
with an isolated seed and single-event lifting, not every learnable stream.
"""

from dataclasses import dataclass
from itertools import combinations, permutations, product
from random import Random

from .discover import refs, rename, learn
from .sandbox import Interventions


@dataclass(frozen=True)
class Pulse:
    write: tuple
    clear: tuple
    read: tuple


def find(alphabet, query, max_names=6):
    """Return access/test pairs. Objects are numbered by order of introduction."""
    if query(()) != 0:
        raise ValueError("zero reset required")
    pulses = []
    for rank in range(max_names + 1):
        before, erase, after = (pulses[-1].write, pulses[-1].clear, pulses[-1].read) \
            if pulses else ((), (), ())
        old = [w for _, w in refs([()] + [p.read for p in pulses], rank + 1)]
        new = [(op, rank) for op in alphabet]

        def candidate():
            for a, b in product(new, repeat=2):
                write = before + (a,) + erase
                read = (b,) + after
                if not query(write + read):
                    continue
                # Two missing operations must each destroy the effect. The
                # pulse must also matter, if a lower pulse already exists.
                if query(before + erase + read) or query(write + after):
                    continue
                if rank and query((a,) + erase + read):
                    continue
                if any(query(write + t) or query(t) for t in old):
                    continue
                # Distinguish all positions, including permutations and one
                # extra object. This excludes a redundant argument.
                if any(query(write + rename(read, ids))
                       for ids in permutations(range(rank + 2), rank + 1)
                       if ids != tuple(range(rank + 1))):
                    continue
                for c in new:
                    clear = (c,)
                    if not any(query(write + clear + t) for t in old + [read]):
                        return Pulse(write, clear, read)
            return None

        result = candidate()
        if result is None:
            return tuple(pulses)
        if rank == max_names:
            raise ValueError("pulse frontier exceeds budget")
        pulses.append(result)
    raise AssertionError


def realize(pulses, support):
    """Construct histories by coalescing common writes on the same object.

    This access compiler assumes a nested overwrite law. Every requested
    row is independently checked below, through terminal behavior.
    """
    support = set(support)
    if not pulses:
        raise ValueError("no isolated access")
    if any(len(key) > len(pulses) or len(set(key)) != len(key) for key in support):
        raise ValueError("invalid address")

    def emit(targets, rank):
        if rank == 1:
            for k in sorted(targets):
                yield from rename(pulses[0].write, k)
            return
        groups = {}
        for key in sorted(targets):
            groups.setdefault(key[-1], set()).add(key[:-1])
        for x, lower in groups.items():
            yield from emit(lower, rank - 1)
            # The extending event appears immediately after the lower pulse.
            capture = pulses[rank - 1].write[len(pulses[rank - 2].write)][0]
            yield capture, x
            for k in sorted(lower):
                yield from rename(pulses[rank - 2].clear, k)

    events = []
    if () in support:
        p = pulses[0]
        events.extend(p.write + p.read + p.clear)
    for r in range(len(pulses), 0, -1):
        events.extend(emit([k for k in support if len(k) == r], r))
    return tuple(events)


def induce(world, seed=0, max_names=6, rows=80, **sampling):
    """First find candidate access words. Then relearn all fields from scratch.

    Probe access is confined to the training simulator. The learner receives
    no ground truth tables or depth. All trials are counted, including reset.
    """
    pilot = Interventions(world, [()], seed, **sampling)
    pulses = find(world.alphabet, pilot.sign, max_names)
    if not pulses:
        raise ValueError("no pulse discovered")
    width = len(pulses) + 1
    reads = ((),) + tuple(p.read for p in pulses)
    address = [k for (_, k), _ in refs(reads, width)]
    rng = Random(seed)
    supports = [set(), *({a} for a in address)]
    # Dense assignments make pair-column equivalences observable without
    # enumerating the state space. Retain the empty and each unit row.
    for _ in range(rows):
        supports.append({a for a in address if rng.getrandbits(1)})
    histories = [realize(pulses, row) for row in supports]
    bank = Interventions(world, histories, seed + 1000, **sampling)
    for (_, key), test in refs(reads, width):
        expected = sum((key in row) << j for j, row in enumerate(supports))
        if bank.sign(test) != expected:
            raise ValueError("unverified access assignment")
    program = learn(world.alphabet, bank, max_names=width)
    if program.tests != reads:
        raise ValueError("disagreement between access and derivative discovery")
    columns = [bank.sign(test) for _, test in refs(reads, width)]
    if not separated(columns, (1 << bank.count) - 1):
        raise ValueError("ambiguous two-input truth tables")
    return program, pulses, dict(pilot=pilot.trials, induction=bank.trials,
                                 rows=bank.count, columns=len(columns),
                                 longest=max(map(len, histories)))


def separated(columns, full):
    """Every constant, literal and essential two-input function is distinct."""
    from .discover import table
    values = {0, full}
    for v in columns:
        values.update((v, full ^ v))
    masks = set(range(16)) - {0, 3, 5, 10, 12, 15}
    for a, b in combinations(columns, 2):
        values.update(table(m, a, b, full) for m in masks)
    n = len(columns)
    return len(values) == 2 + 2 * n + 5 * n * (n - 1)
