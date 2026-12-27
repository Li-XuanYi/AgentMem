"""Search for a field subset that separates every observed event signature.

All support information used in the search is available from training
receipts. The held-out monitor is for evaluation only. A field restriction
does not necessarily commute with BFS: a formerly longer path can surface.
"""

from heapq import heappop, heappush
from itertools import combinations, product
import json

from .bindings import flip, selected, trace
from .flow import Edge, Rule, compile_rule, marginal


def restrict(event, keys):
    words = [(word, side) for word, side in json.loads(event)
             if all(abs(i) in keys for i in word)]
    return json.dumps(words, separators=(",", ":"))


def signatures(bank, keys):
    # The empty label is always protected. Mirror augmentation preserves ties.
    return {"[]"} | {restrict(e.event, keys)
                     for row in bank for e in (row.edge, flip(row.edge))}


def project(rule, bank, cost, max_fields=12):
    """Fewest retained fields, then smallest serving program, then field ID."""
    keys = selected(rule)
    labels = signatures(bank, keys)
    if len(keys) > max_fields:
        return rule, keys, labels
    for size in range(len(keys)+1):
        candidates = []
        for items in combinations(sorted(keys), size):
            small = set(items)
            codes = {label: restrict(label, small) for label in labels}
            if len(set(codes.values())) < len(labels):
                continue
            writes = {}
            for e, vote in rule.writes.items():
                if e.event not in labels:
                    # Nonobserved synthetic topology placeholders use default 0.
                    if vote:
                        raise ValueError("missing observed label")
                    continue
                writes[Edge(e.u, e.v, codes[e.event])] = vote
            candidate = Rule(rule.inside, writes, rule.bound, {})
            if selected(candidate) != small:
                raise ValueError("projection lost a required field")
            candidates.append((cost(candidate), items, candidate))
        if candidates:
            _, items, winner = min(candidates)
            return winner, set(items), labels
    raise AssertionError("identity should preserve labels")


def alias_test(old, small, labels, new_labels):
    """Additional unprojected receipts could expose a need to split the code."""
    enlarged = labels | {restrict(event, old) for event in new_labels}
    return len({restrict(event, small) for event in enlarged}) < len(enlarged)


def coarsen(flow, fields):
    """Project only the event. The endpoints are assumed separately observable."""
    result = {}
    for e, pair in flow.items():
        code = Edge(e.u, e.v, restrict(e.event, fields))
        mass = result.setdefault(code, [0, 0])
        for b in (0, 1):
            mass[b] += pair[b]
    return result


def unions(flow, cost):
    """Exact sparse search over unions of complete observable paths.

    A minimum subset cannot contain an unused field. Each field belongs
    to a token surviving the projection, so such unions suffice.
    """
    groups = {frozenset(map(abs, word)) for e in flow for word, _ in json.loads(e.event)}
    optimum = compile_rule(flow).bound
    queue, seen, best = [(0, ())], {()}, None
    while queue:
        size, items = heappop(queue)
        if best is not None and size > best[0]:
            break
        fields = set(items)
        policy = compile_rule(coarsen(flow, fields))
        if policy.bound == optimum:
            candidate = (size, cost(policy), items, policy)
            if best is None or candidate[:3] < best[:3]:
                best = candidate
        elif best is None:
            for group in groups:
                bigger = tuple(sorted(fields | group))
                if bigger not in seen:
                    seen.add(bigger)
                    heappush(queue, (len(bigger), bigger))
    if best is None:
        raise AssertionError("identity should match the unrestricted cut")
    return best[3], set(best[2])


def challenges(flow, side):
    """One disjunction per pair of conflicting majority votes on this cut.

    Event words are canonical sets of (signed field sequence, option).
    Preserving any one complete word from the symmetric difference is
    necessary and sufficient to tell the pair apart.
    """
    by_pair = {}
    for edge, (a, b) in flow.items():
        if edge.u in side and edge.v not in side and a != b:
            groups = by_pair.setdefault((edge.u, edge.v), ([], []))
            words = {(tuple(w), i) for w, i in json.loads(edge.event)}
            groups[b > a].append(words)
    for negatives, positives in by_pair.values():
        for left, right in product(negatives, positives):
            yield frozenset(frozenset(map(abs, w)) for w, i in left ^ right)


def covers(clauses, fields, limit):
    """Branch only when an actual collision remains. Multiplicity is irrelevant."""
    if len(fields) > limit:
        return
    pending = [clause for clause in clauses if not any(g <= fields for g in clause)]
    if not pending:
        yield fields
        return
    # Discard supersets. Any necessary further fields will be requested again.
    choices = {g - fields for g in min(pending, key=len)}
    for extra in choices:
        if not any(other < extra for other in choices):
            yield from covers(pending, fields | extra, limit)


def minimal(flow, cost):
    """Jointly synthesize the cut and field tests. Small observer graphs only."""
    nodes = sorted({v for e in flow for v in (e.u, e.v)} - {0, 1})
    if len(nodes) > 12:
        return unions(flow, cost)
    optimum = compile_rule(flow).bound
    best, seen = None, set()
    for bits in product((0, 1), repeat=len(nodes)):
        side = {0} | {v for v, on in zip(nodes, bits) if on}
        if sum(min(ab) for e, ab in flow.items()
               if e.u in side and e.v not in side) != optimum:
            continue
        clauses = set(challenges(flow, side))
        for fields in covers(clauses, frozenset(), best[0] if best else float("inf")):
            if fields in seen or (best and len(fields) > best[0]):
                continue
            seen.add(fields)
            policy = compile_rule(coarsen(flow, fields))
            assert policy.bound == optimum
            candidate = (len(fields), cost(policy), tuple(sorted(fields)), policy)
            if best is None or candidate[:3] < best[:3]:
                best = candidate
    if best is None:
        raise AssertionError("identity should match the unrestricted cut")
    return best[3], set(best[2])


def joint(bank, cost):
    flow = marginal(bank)
    for row in bank:
        flow.setdefault(flip(row.edge), [0, 0])[1-row.vote] += row.weight
    # Endpoints constrain the cut even for previously unseen transitions.
    for mask in range(8):
        example = [(((1,), 0),) if (mask >> t) & 1 else () for t in range(3)]
        for e in trace(example):
            flow.setdefault(Edge(e.u, e.v, "[]"), [0, 0])
    return minimal(flow, cost)
