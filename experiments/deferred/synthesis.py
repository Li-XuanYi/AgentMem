"""Terminal credit to a controller or a checkable reason to invent another bit."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from .summary import Rule, dot, functional, indices


@dataclass(frozen=True)
class Trial:
    record: object
    request: int
    action: int
    reward: int

    @property
    def label(self):
        # The small deterministic task has exactly two possible actions.
        return self.action ^ (1-self.reward)


def unpack_tags(v, k):
    # Convert [x, h*x] to [(!h)*x, h*x]. Works on prefix parities as well.
    return v ^ (v >> k)


def archive(trial, gate):
    k = trial.record.widths[0]
    if gate is None:
        record = trial.record.base()
        def convert(v):
            return v
    else:
        _, record = trial.record.install(gate)
        def convert(v):
            return unpack_tags(v, k)
    total = convert(record.totals[-1])
    rows = tuple((convert(v), convert(point) ^ total) for v, point in record.rows)
    if not all(v.bit_count() == 1 for v, _ in rows):
        raise ValueError("this synthesizer needs categorical observations")
    return total, rows, trial.label


def equation(example, reset):
    total, rows, _ = example
    checked = 0
    for v, suffix in rows:
        checked |= v
        if v & reset:
            return v ^ suffix, checked
    return total, checked


def solve_mask(examples, reset):
    """Either a compatible value mask or an odd feedback dependence."""
    pivots = {}
    used = []
    for i, row in enumerate(examples):
        x, touched = equation(row, reset)
        used.append(touched)
        b = row[2]
        trace = 1 << i
        while x:
            j = x.bit_length()
            if j not in pivots:
                pivots[j] = x, b, trace
                break
            u, v, support = pivots[j]
            x ^= u
            b ^= v
            trace ^= support
        if not x and b:
            fixed = 0
            for t in indices(trace):
                fixed |= used[t]
            return None, (fixed, reset & fixed, trace)
    value = 0
    for j, (x, b, _) in sorted(pivots.items()):
        if b ^ dot(x, value):
            value |= 1 << (j-1)
    return value, None


@lru_cache(maxsize=16)
def columns(k):
    # One bit per reset predicate, independently of individual trajectories.
    return tuple(sum(1 << a for a in range(1 << k) if (a >> j) & 1) for j in range(k))


def covered(k, fixed, assignment):
    same = (1 << (1 << k))-1
    for j in indices(fixed):
        column = columns(k)[j]
        same &= column if (assignment >> j) & 1 else ~column
    return same


def infer(examples, k):
    """A conflict rules out all assignments with the same inspected prefix."""
    clauses = []
    left = (1 << (1 << k))-1
    while left:
        reset = (left & -left).bit_length()-1
        value, conflict = solve_mask(examples, reset)
        if value is not None:
            return Rule(reset, value & reset, value & ~reset), clauses
        clauses.append(conflict)
        left &= ~covered(k, *conflict[:2])
    return None, clauses


def verify(examples, k, clauses):
    """Check the supports, inspected bits and full coverage without refitting."""
    left = (1 << (1 << k))-1
    for fixed, assignment, trace in clauses:
        if trace.bit_length() > len(examples) or fixed >= 1 << k or assignment & ~fixed:
            return False
        parity = label = 0
        for i in indices(trace):
            x, used = equation(examples[i], assignment)
            if used & ~fixed:
                return False
            parity ^= x
            label ^= examples[i][2]
        if parity or label != 1:
            return False
        left &= ~covered(k, fixed, assignment)
    return not left


def fit(trials, *, gates=True, check=False):
    k = trials[0].record.widths[0]
    requests = sorted({t.request for t in trials})
    groups = {q: [t for t in trials if t.request == q] for q in requests}
    stats = dict(rejected=0, clauses=0, excluded=0, different_trials=0, first_core=0)
    for gate in [None, *(range(1, 1 << k) if gates else ())]:
        width = k if gate is None else 2*k
        rules = {}
        for q in requests:
            examples = [archive(t, gate) for t in groups[q]]
            rule, clauses = infer(examples, width)
            if rule is None:
                if check and not verify(examples, width, clauses):
                    raise AssertionError("invalid conflict")
                union = 0
                for _, _, trace in clauses:
                    union |= trace
                stats["rejected"] += 1
                stats["clauses"] += len(clauses)
                stats["excluded"] += 1 << width
                stats["different_trials"] = max(stats["different_trials"], union.bit_count())
                if gate is None:
                    stats["first_core"] = union.bit_count()
                break
            rules[q] = rule
        else:
            return (gate, rules), stats
    return None, stats


def predict(model, record, q):
    gate, rules = model
    total, rows, _ = archive(Trial(record, q, 0, 1), gate)
    rule = rules[q]
    v, _ = equation((total, rows, 0), rule.reset)
    return dot(v, rule.value | rule.flip)


def invent_tests(trials, model):
    """Shortest separating continuations for a fixed gate and reset predicate.

    Reachability uses linear span in two tag blocks with an affine coordinate.
    Each returned rival is checked on every old trial. Absence of a rival has
    scope only within the fixed structure, unlike exhaustive opposite checking.
    """
    k = trials[0].record.widths[0]
    gate, rules = model
    width = k if gate is None else 2*k
    tests = []
    for q, rule in rules.items():
        old = [equation(archive(t, gate), rule.reset)[0] for t in trials if t.request == q]
        queue = deque([(0, 0, ())])
        pivots = {}
        while queue:
            tag, z, path = queue.popleft()
            key = (z | (1 << width)) << (tag*(width+1))
            while key:
                p = key.bit_length()
                if p not in pivots:
                    pivots[p] = key
                    break
                key ^= pivots[p]
            if not key:
                continue
            try:
                delta = functional([(v, 0) for v in old]+[(z, 1)])
            except ValueError:
                for symbol in range(k):
                    v = 1 << (symbol + tag*k)
                    new_tag = tag ^ (((gate or 0) >> symbol) & 1)
                    queue.append((new_tag, v if rule.reset & v else z ^ v,
                                  path+(symbol,)))
                continue
            changed = (rule.value | rule.flip) ^ delta
            alt = Rule(rule.reset, changed & rule.reset, changed & ~rule.reset)
            rival = gate, {**rules, q: alt}
            assert all(predict(rival, t.record, t.request) == t.label for t in trials)
            tests.append((len(path), path, q, rival))
            break
    return sorted(tests, key=lambda t: t[:3])
