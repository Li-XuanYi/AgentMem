"""The learner sees terminal actions, success bits and one-bit membership flags."""

from .derive import prove, relations
from .testsynth import boxes, choose, literal


def discover(k, contract, repeats, cap, pooled=True, derive=True):
    """Build action effects until every right extension has an installed rule."""
    reps = [()]
    rows = [[None]*k]
    evidence, proofs = [], []
    classes = {}
    for source, base in enumerate(reps):
        for event in range(k):
            if source and classes[event] < event:
                rows[source][event] = rows[source][classes[event]]
                continue
            extension = base+(event,)
            if derive:
                proof = prove(extension, reps, relations(rows, reps))
                if proof:
                    target = reps.index(proof[-1])
                    rows[source][event] = target
                    proofs.append(tuple(proof))
                    continue
            if pooled:
                prefix = boxes(rows, source, len(base))
                symbols = tuple(i for i in range(k) if classes.get(i, i) == event)
                probes = [b+(symbols,) for b in prefix]
            else:
                probes = [literal(extension)]
            for i, word in enumerate(reps):
                alternatives = boxes(rows, i, len(word)) if pooled else (literal(word),)
                plan = choose(k, probes, alternatives)
                for attempt in range(1, repeats+1):
                    left, right = contract(plan)
                    labels = [a ^ (1-ok) for a, ok in (left, right)]
                    if labels[0] != labels[1]:
                        evidence.append((source, event, i, plan, attempt, True))
                        break
                else:
                    evidence.append((source, event, i, plan, repeats, False))
                    rows[source][event] = i
                    break
            else:
                if len(rows) >= cap:
                    raise OverflowError("capacity reached before closure")
                rows[source][event] = len(rows)
                rows.append([None]*k)
                reps.append(extension)
            if not source:
                classes[event] = rows[0].index(rows[0][event])
    return tuple(tuple(row) for row in rows), tuple(reps), evidence, proofs


def fold(rows, word, state=0):
    for e in word:
        state = rows[state][e]
    return state


def calibrate(rows, q, samples):
    """Calibrate the new machine on independent fresh streams. Never use twins."""
    out = [[None]*q for _ in rows]
    i = -1
    for i, (state, query, action, reward) in enumerate(samples):
        value = action ^ (1-reward)
        if out[state][query] not in (None, value):
            raise ValueError("proposed state loses a rewarded distinction")
        out[state][query] = value
        if all(None not in r for r in out):
            return tuple(tuple(x) for x in out), i+1
    return tuple(tuple(x) for x in out), i+1


def minimize(rows, answers):
    """Once absolute rewards are available, lose effects that agree from the start."""
    tags = [0]*len(rows)
    while True:
        ids, shorter = {}, []
        for row, action in zip(rows, answers):
            profile = action, tuple(tags[z] for z in row)
            shorter.append(ids.setdefault(profile, len(ids)))
        if shorter == tags:
            break
        tags = shorter
    first = [tags.index(i) for i in range(max(tags)+1)]
    return (tuple(tuple(tags[v] for v in rows[i]) for i in first),
            tuple(answers[i] for i in first), tuple(tags))
