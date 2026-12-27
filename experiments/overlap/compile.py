"""Search new path groupings using sealed responses. No trajectory access here."""

from collections import Counter
from dataclasses import dataclass

from .credit import state


LIMITS = (256, 512, 1024)


def positions(receipts, program):
    policy = state(program)
    return [(r.slots, r.resolve(policy)) for r in receipts]


def pointers(rows, cap):
    """One blind ordinal per requested argument, including repeated positions."""
    votes = Counter()
    for slots, labels in rows:
        for (exact, generic), index in slots:
            width, tier, rank = labels[index]
            if width <= cap and rank <= 255:
                votes[generic, tier, rank] += 1
    # Share credits between tools with the same leaf. Specialize a field only
    # when it improves on its shared rule by more than adding another rule.
    decoder = {}
    for (dest, tier, rank), _ in votes.most_common():
        decoder.setdefault(dest, (tier, rank))
    exact_votes = Counter()
    already = Counter()
    for slots, labels in rows:
        for (exact, generic), i in slots:
            width, tier, rank = labels[i]
            if width <= cap and rank <= 255:
                exact_votes[exact, generic, tier, rank] += 1
                already[exact] += int(decoder.get(generic) == (tier, rank))
    proposals = [(v, k, t, r, None) for (k, t, r), v in votes.items() if decoder[k] == (t, r)]
    proposals += [(v-already[k], k, t, r, g)
                  for (k, g, t, r), v in exact_votes.items() if v > already[k]]
    # If a parent is skipped the fitted child still works independently.
    chosen = {}
    for _, k, t, r, _ in sorted(proposals, key=lambda row: -row[0]):
        chosen.setdefault(k, (t, r))
    return chosen


def write_decoder(decoder):
    return b"".join(d.to_bytes(4, "big")+bytes([t, j]) for d, (t, j) in decoder.items())


def read_decoder(packet):
    if len(packet) % 6:
        raise ValueError("incomplete reader")
    return {int.from_bytes(packet[i:i+4], "big"): tuple(packet[i+4:i+6])
            for i in range(0, len(packet), 6)}


def correct(slots, labels, decoder, limit):
    return sum(labels[k][0] <= limit and decoder.get(d[0], decoder.get(d[1])) == labels[k][1:] for d, k in slots)


@dataclass
class Result:
    program: tuple
    reader: dict
    utility: tuple
    sets: tuple


def estimate(rows, program, budget, reader):
    # Header bytes are the rule and reader counts and the live cutoff.
    free = budget-3-5*sum(len(keys) for _, keys in program)-6*len(reader)
    if free < 0:
        raise ValueError("negative live storage")
    sets = []
    kept = read = 0
    for slots, labels in rows:
        n = len(slots)
        present = sum(labels[k][0] <= free for _, k in slots)
        hits = correct(slots, labels, reader, free)
        sets.append((present == n, hits == n))
        kept += present
        read += hits
    return free, tuple(sets), kept, read


def score(receipts, program):
    rows = positions(receipts, program)
    # Fit the reader without conditioning on the evaluation budget. At most 16
    # field types. This caps persistent code across tiny tasks.
    decoder = dict(list(pointers(rows, LIMITS[-1]).items())[:16])
    supports = actions = fields = copies = 0
    calls = []
    for budget in LIMITS:
        _, test, retained, hits = estimate(rows, program, budget, decoder)
        supports += sum(a for a, _ in test)
        actions += sum(b for _, b in test)
        fields += retained
        copies += hits
        calls.extend(test)
    utility = (actions+supports, actions, copies+fields, copies, -len(state(program)))
    return Result(program, decoder, utility, tuple(calls))


def add(program, p):
    """Invent a tier, extend one or put a newly split path ahead of an older one."""
    for recent in (True, False):
        yield program+((recent, (p,)),)
        if program:
            yield ((recent, (p,)),)+program
    for i, (recent, paths) in enumerate(program):
        yield program[:i]+((recent, tuple(sorted(paths+(p,)))),)+program[i+1:]


def revise(program):
    for i, (recent, paths) in enumerate(program):
        yield program[:i]+((not recent, paths),)+program[i+1:]
        for p in paths:
            others = tuple(q for q in paths if q != p)
            reduced = program[:i]+(((recent, others),) if others else ())+program[i+1:]
            yield reduced
            if others:
                yield reduced+((recent, (p,)),)
        if i:
            previous = program[i-1]
            yield program[:i-1]+(program[i], previous)+program[i+1:]
            yield program[:i-1]+((recent, tuple(sorted(previous[1]+paths))),)+program[i+1:]


def opportunities(receipts):
    return Counter(r.paths[i] for r in receipts for y in r.targets
                   for i in sorted({p for p, _, _ in y.options}))


def difference(a, b):
    return dict(gained=sum(y and not x for (_, x), (_, y) in zip(a.sets, b.sets)),
                lost=sum(x and not y for (_, x), (_, y) in zip(a.sets, b.sets)))


def outcomes(receipts, config, budget):
    rows = positions(receipts, config.program)
    free = budget-3-5*len(state(config.program))-6*len(config.reader)
    for slots, marks in rows:
        yield tuple((marks[i][0] <= free,
                     bool(correct(((key, i),), marks, config.reader, free)))
                    for key, i in slots)


def harms_field(receipts, old, new):
    for budget in LIMITS:
        for a, b in zip(outcomes(receipts, old, budget), outcomes(receipts, new, budget), strict=True):
            if any((w and not y) or (x and not z) for (w, x), (y, z) in zip(a, b, strict=True)):
                return True
    return False


def learn(receipts, steps=8, protect=False, *, singletons=False, start=()):
    support = opportunities(receipts)
    current = score(receipts, start)
    log = []
    tried = set()
    trajectory = [current]
    for _ in range(steps):
        incumbent = current.program
        active = state(incumbent)
        options = list(revise(incumbent))
        for path, _ in [(p, n) for p, n in support.most_common() if p not in active][:10]:
            options.extend(add(incumbent, path))
        winner = current
        for proposal in options:
            if singletons and any(len(paths) > 1 for _, paths in proposal):
                continue
            if proposal in tried:
                continue
            tried.add(proposal)
            result = score(receipts, proposal)
            if result.utility > winner.utility:
                if protect and any((a and not c) or (b and not d)
                                   for (a, b), (c, d) in zip(current.sets, result.sets)):
                    continue
                if protect == "fields" and harms_field(receipts, current, result):
                    continue
                winner = result
        if winner is current:
            break
        log.append(dict(delta=difference(current, winner), train=winner.utility))
        trajectory.append(winner)
        current = winner
    return trajectory, log, len(tried)


def exclude(program, path):
    return tuple((recent, tuple(p for p in keys if p != path))
                 for recent, keys in program if any(p != path for p in keys))


def genealogy(receipts, history):
    """Contribution of each surviving source under two different descendants.

    Remove just its route, compact tiers and re-fit the reader at each snapshot.
    """
    final = history[-1]
    result = {}
    for path in state(final.program):
        born = next(r for r in history if path in state(r.program))
        def gain(prog):
            base = score(receipts, exclude(prog.program, path))
            return prog.utility[0]-base.utility[0]
        result[path] = [gain(born), gain(final)]
    return result
