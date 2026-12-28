"""J1. Compare observed prefixes and legal reused continuations separately."""
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from itertools import combinations, product


def _json(x):
    if isinstance(x, Enum):
        return _json(x.value)
    if is_dataclass(x):
        return {f.name: _json(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, (set, frozenset)):
        items = [_json(v) for v in x]
        try:
            return sorted(items)
        except TypeError:
            return sorted(items, key=repr)
    if isinstance(x, (tuple, list)):
        return [_json(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    return x


@dataclass(frozen=True)
class _Hit:
    days: int
    kind: str
    slot: int | None
    outputs: tuple


def _advance(case, day, events, source):
    actions = []
    for event in events:
        if case.config.location == source.Situation.RESOLVED:
            raise ValueError("input after resolution")
        case, answer = source.receive(case, day, event)
        actions.append(answer)
    timer = report = None
    if case.config.location != source.Situation.RESOLVED:
        case, timer = source.chase(case, day)
        if case.config.location != source.Situation.RESOLVED:
            report = case.report(day)
    return case, actions, timer, report


def _compare(a, b, start, tape, source):
    """Require the entire distinguishing day to be legal on both sides."""
    for n, events in enumerate(tape, 1):
        try:
            a, aa, ta, ra = _advance(a, start + n, events, source)
            b, ab, tb, rb = _advance(b, start + n, events, source)
        except ValueError:
            return None
        for i, answers in enumerate(zip(aa, ab), 1):
            if answers[0] != answers[1]:
                return _Hit(n, "action", i, answers)
        if ta != tb:
            return _Hit(n, "timer", None, (ta, tb))
        if ra != rb and not getattr(source, 'action_only', False):
            return _Hit(n, "report", None, (ra, rb))
        if a == b or a.config.location == source.Situation.RESOLVED:
            return None
    return None


def _maximum_clique(graph):
    best = []

    def visit(selected, available):
        nonlocal best
        if len(selected) > len(best):
            best = selected
        while len(selected) + len(available) > len(best):
            v = available.pop()
            visit(selected + [v], [u for u in available if u in graph[v]])

    visit([], list(reversed(graph)))
    return best


def _example(day, states, ids, tape, donor, hit):
    left = states[0]
    regs = [vars(s.config.registers) for s in states]
    changes = {k: [v, regs[1][k]] for k, v in regs[0].items() if v != regs[1][k]}
    return _json(dict(start=day, cases=ids, public=left.public(day), hidden=changes,
                      input_from=donor, inputs=tape[:hit.days], days=hit.days,
                      first_day=day + hit.days, kind=hit.kind,
                      event_index=hit.slot, outputs=hit.outputs))


class _Summary:
    def __init__(self):
        self.support = set()
        self.types = Counter()
        self.edges = self.groups = 0
        self.shortest = self.longest = self.clique = None
        self.size = 0

    def add(self, day, states, ids, hits):
        # Count a case pair once even when both donor tapes distinguish it.
        self.support.update((seed, name, day) for seed, name in ids)
        self.types[min(hits, key=lambda entry: entry[0].days)[0].kind] += 1
        for hit, tape, donor in hits:
            if not self.shortest or hit.days < self.shortest["days"]:
                self.shortest = _example(day, states, ids, tape, donor, hit)
            if not self.longest or hit.days > self.longest["days"]:
                self.longest = _example(day, states, ids, tape, donor, hit)

    def group(self, day, graph, representatives):
        self.edges += len(representatives)
        self.groups += int(bool(representatives))
        vertices = _maximum_clique(graph)
        if len(vertices) > self.size:
            self.size = len(vertices)
            # A vertex is a material state. Different edges may use different
            # observed occurrences of that state, all with this same public key.
            self.clique = dict(start=day, vertices=_json(vertices), edges=[
                dict(i=i, j=j, **_example(*representatives[vertices[i], vertices[j]]))
                for i, j in combinations(range(self.size), 2)])

    def result(self):
        return dict(pairs=sum(self.types.values()), case_days=len(self.support),
                    edges=self.edges, groups=self.groups, types=dict(self.types),
                    shortest=self.shortest, longest=self.longest,
                    clique_size=self.size, bits=max(0, self.size - 1).bit_length(),
                    clique=self.clique)


def _group(day, members, source, summaries):
    states = list(members)
    graphs = [{s: set() for s in states} for _ in summaries]
    examples = [{} for _ in summaries]
    for a, b in combinations(states, 2):
        # A tape's result depends only on material states and the shared key.
        cache = {}
        for (ida, ta), (idb, tb) in product(members[a], members[b]):
            for tape in (ta, tb):
                if tape not in cache:
                    cache[tape] = _compare(a, b, day, tape, source)
            replay = [(cache[t], t, owner) for t, owner in ((ta, ida), (tb, idb))
                      if cache[t] is not None]
            if not replay:
                continue
            hit = cache[ta]
            natural = replay[:1] if hit and ta[:hit.days] == tb[:hit.days] else []
            for summary, graph, reps, hits in zip(summaries, graphs, examples, (natural, replay)):
                if not hits:
                    continue
                summary.add(day, (a, b), (ida, idb), hits)
                if (a, b) not in reps:
                    graph[a].add(b)
                    graph[b].add(a)
                    h, t, donor = hits[0]
                    reps[a, b] = (day, (a, b), (ida, idb), t, donor, h)
    for summary, graph, reps in zip(summaries, graphs, examples):
        summary.group(day, graph, reps)


def _analyze(records, source):
    buckets = defaultdict(lambda: defaultdict(list))
    total = 0
    for seed, checkpoints, inbound in records:
        for name, days in checkpoints.items():
            events = inbound.get(name, {})
            tape = tuple(events.get(d, ()) for d in range(1, 15))
            for d, case in days.items():
                buckets[d, case.public(d)][case].append(((seed, name), tape[d:]))
                total += 1
    natural, replay = _Summary(), _Summary()
    ambiguous = ambiguous_days = state_pairs = candidate_pairs = 0
    for (day, key), members in buckets.items():
        if len(members) == 1:
            continue
        ambiguous += 1
        ambiguous_days += sum(map(len, members.values()))
        for a, b in combinations(members.values(), 2):
            state_pairs += 1
            candidate_pairs += len(a) * len(b)
        _group(day, members, source, (natural, replay))
    return dict(case_days=total, groups=len(buckets), ambiguous_groups=ambiguous,
                ambiguous_case_days=ambiguous_days, state_pairs=state_pairs,
                candidate_pairs=candidate_pairs, natural=natural.result(), replay=replay.result())


def analyze(records):
    """Count unordered cross-state case-day pairs. Replay includes natural pairs.

    For pairs with two witnesses, type uses the shorter one, ties in record
    order. The extremes consider both. No day beyond 14 is extrapolated.
    """
    from . import source
    return _analyze(records, source)
