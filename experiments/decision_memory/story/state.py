"""Shared typed events and bounded state. No feedback or gold at prediction time."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import random
import re

PEOPLE = ("Mary", "John", "Daniel", "Sandra")
THINGS = ("apple", "football", "milk")
PLACES = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
VERBS = ("got", "grabbed", "picked up", "took", "left", "discarded", "put down", "dropped")
HAND = frozenset(VERBS[:4])
EVENT = re.compile(
    r"\b(" + "|".join(PEOPLE) + r") (?:(?:went back|went|travelled|journeyed|moved) "
    r"to the (" + "|".join(PLACES) + r")|(" + "|".join(VERBS) + r") the ("
    + "|".join(THINGS) + r")(?: there)?)\."
)
QUESTION = re.compile(r"Where (?:is|was) the (\w+)(?: before the (\w+))?\?")


@dataclass(frozen=True)
class Event:
    person: int
    place: int  # 0 unknown/handling, 1-6 real
    item: int
    verb: str
    offset: int


def parse(text):
    for m in EVENT.finditer(text):
        name, place, verb, item = m.groups()
        yield Event(PEOPLE.index(name), PLACES.index(place) + 1 if place else 0,
                    THINGS.index(item) if item else -1, verb or "", m.start())


def query(question):
    item, prior = QUESTION.fullmatch(question.strip()).groups()
    return THINGS.index(item), PLACES.index(prior) + 1 if prior else 0


def answer(events, question, active, ttl=None):
    """31 bytes. State layout: four people, three items x (current, six prior, owner, age)."""
    person = bytearray(4)
    items = [bytearray(9) for _ in THINGS]

    def arrive(s, loc):
        if loc and loc != s[0]:
            s[loc] = s[0]
            s[0] = loc

    for e in events:
        if e.place:
            person[e.person] = e.place
            for s in items:
                if s[7] == e.person + 1 and (ttl is None or s[8] < ttl):
                    arrive(s, e.place)
                    s[8] = min(255, s[8] + 1)
        else:
            s = items[e.item]
            arrive(s, person[e.person])
            s[7] = e.person + 1 if e.verb in active else 0
            s[8] = 0
    item, field = query(question)
    loc = items[item][field]
    return PLACES[loc - 1] if loc else ""


def path(events, question):
    """For analysis and training only. Last two mentions and intervening moves."""
    item, _ = query(question)
    loc = [0] * 4
    mentions = []
    for i, e in enumerate(events):
        if e.place:
            loc[e.person] = e.place
        if e.item == item:
            mentions.append((i, e, loc[e.person]))
    if not mentions:
        return None
    last, end, origin = mentions[-1]
    after = [e for e in events[last + 1:] if e.person == end.person and e.place]
    if not after:
        return None
    prior, before = 0, []
    if len(mentions) > 1:
        start, initial, prior = mentions[-2]
        if end.person == initial.person:
            before = [e.place for e in events[start+1:last] if e.person == end.person and e.place]
    return end.verb, origin, [e.place for e in after], prior, before, after[0].offset - end.offset


def feedback(events, question, judge):
    """B1. Two terminal binary rewards. No access to the label or supporting facts."""
    info = path(events, question)
    if not info:
        return None
    verb, src, moves, *_ = info
    if len(moves) != 1 or not src or src == moves[0]:
        return None
    diff = judge(moves[0]) - judge(src)
    return verb, (src, moves[0]), diff


def fit(samples, shuffle=None):
    keys = [key for _, key, _ in samples]
    if shuffle is not None:
        rng = random.Random(shuffle)
        dest = [k[1] for k in keys]
        rng.shuffle(dest)
        keys = [(k[0], d) for k, d in zip(keys, dest)]
    groups = defaultdict(Counter)
    for (_, _, delta), key in zip(samples, keys):
        groups[key][delta] += 1
    signed, direct = Counter(), Counter()
    supported = 0
    for (verb, _, delta), key in zip(samples, keys):
        direct[verb] += delta
        if delta and groups[key][-delta]:
            signed[verb] += delta
            supported += 1
    return positive(signed), positive(direct), supported


def positive(counts):
    return frozenset(v for v, count in counts.items() if count > 0)


def curves(events, question, judge):
    info = path(events, question)
    if not info:
        return None
    verb, _, after, prior, before, _ = info
    if not before or not prior:
        return None
    vals = [judge(x) for x in [prior] + before + after]
    boundary = len(before)
    clean = (not any(vals[:boundary]) and vals[boundary] and not any(vals[boundary+1:]))
    return verb, bool(clean), vals[-1] - vals[boundary], len(vals)
