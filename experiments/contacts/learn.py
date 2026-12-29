"""Delayed prediction and version-space elimination, independent of the evaluation labels."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random

from .language import Memory, argument
import re

MODES = ("free", "live", "snap")


@dataclass(frozen=True)
class Contact:
    template: int
    a: str
    b: str
    prior: str | None
    current: tuple
    gap: int

    def compatible(self, mode):
        if mode == "free":
            return set(dict(self.current))
        if mode == "live":
            return {self.a}
        if mode != "snap":
            raise ValueError(mode)
        return {a for a, value in self.current if not value or not self.prior or value == self.prior}

    def loss(self, mode):
        allowed = self.compatible(mode)
        n = len(self.current)
        if not allowed:
            return math.log(n)
        p = .05/n+(.95/len(allowed) if self.b in allowed else 0.)
        return -math.log(p)


def contacts(episodes, centers, side):
    for events in episodes:
        f, last = dict.fromkeys(centers), {}
        for i, (relation, pattern, a, v) in enumerate(events):
            if relation != side:
                f[a] = v
            else:
                if v in last:
                    t, source, prior, j = last[v]
                    yield Contact(t, source, a, prior, tuple(f.items()), i-j)
                last[v] = pattern, a, f[a], i


def fit(rows, patterns):
    errors = {t: {m: 0. for m in MODES} for t in patterns}
    for r in rows:
        for m in MODES:
            errors[r.template][m] += r.loss(m)
    policy = {t: min(MODES, key=e.get) for t, e in errors.items()}
    return policy, errors


def loss(rows, policy):
    return sum(r.loss(policy[r.template]) for r in rows)/len(rows) if rows else None


def fit_unlabelled(lex, episodes):
    options = []
    for side in range(2):
        templates = [i for i, (s, _) in enumerate(lex.patterns) if s == side]
        rows = list(contacts(episodes, lex.centers, side))
        policy, errors = fit(rows, templates)
        options.append((math.log(len(lex.centers))-loss(rows, policy), side,
                        templates, rows, policy, errors))
    _, side, ts, rows, policy, errors = max(options, key=lambda r: r[0])
    rng = random.Random(56)
    shuffled = []
    for r in rows:
        values = [v for _, v in r.current]
        rng.shuffle(values)
        shuffled.append(Contact(r.template, r.a, r.b, r.prior, tuple(zip(lex.centers, values)), r.gap))
    by = {t: [r for r in rows if r.template == t] for t in ts}
    same = {t: sum(r.a == r.b for r in group) for t, group in by.items()}
    starts = {t: Counter() for t in ts}
    for events in episodes:
        seen = Counter()
        for s, t, a, x in events:
            if s == side:
                starts[t][seen[x] % 2] += 1
                seen[x] += 1
    def binary(flag):
        return "live" if flag else "snap"
    controls = dict(
        contact=policy,
        repeat={t: binary(2*same[t] > len(by[t])) for t in ts},
        frequent={t: binary(same[t] > max(Counter((r.b, r.a) for r in group
                                                 if r.b != r.a).values(), default=0))
                  for t, group in by.items()},
        changed={t: binary(same[t] == len(by[t])) for t in ts},
        alternate={t: binary(starts[t][0] >= starts[t][1]) for t in ts},
        adjacent=fit([r for r in rows if r.gap == 1], ts)[0],
        shuffle=fit(shuffled, ts)[0],
        live={t: "live" for t in ts}, snap={t: "snap" for t in ts})
    survivors = {}
    conflicts = []
    for t in ts:
        valid = [mode for mode in ("live", "snap") if all(
            r.b in r.compatible(mode) for r in by[t])]
        if not valid:
            conflicts.append(t)
        survivors[t] = valid or ["live", "snap"]
    report = dict(savings_per_contact=[opt[0] for opt in options], rows=len(rows),
                  contacts={t: len(group) for t, group in by.items()}, same=same,
                  gap_one=sum(r.gap == 1 for r in rows), errors=errors,
                  allowed=survivors, conflicts=conflicts)
    return side, controls, survivors, report


def witnesses(lex, side, parser, pool):
    """Unpaid input and query only. Each tuple splits exactly one coordinate."""
    policies = [{t: mode for t, (s, _) in enumerate(lex.patterns) if s == side}
                for mode in ("live", "snap")]
    for i, (text, q) in enumerate(pool):
        events = list(parser(text))
        key = argument(re.findall(r"\w+", q), lex.sides[side])
        at = [t for s, t, _, v in events if s == side and v == key]
        if not at:
            continue
        answers = []
        for policy in policies:
            state = Memory(lex, side, policy)
            for event in events:
                state.write(event)
            answers.append(state.answer(2, q))
        if all(answers) and answers[0] != answers[1]:
            yield i, at[-1], *answers


def select_queries(allowed, tests):
    """The first split per unresolved coordinate is optimal for unary tests."""
    selected = {}
    for row in tests:
        if len(allowed[row[1]]) > 1:
            selected.setdefault(row[1], row)
    return list(selected.values())


def paid(controls, survivors, tests, judge, n):
    all_free = {t: ["live", "snap"] for t in survivors}
    identity = {t: ["snap"] if mode == "snap" else ["live", "snap"]
                for t, mode in controls["changed"].items()}
    settings = {"legal": survivors, "identity": identity, "direct": all_free}
    records, new = {}, {}
    for key, modes in settings.items():
        chosen = select_queries(modes, tests)
        fixed = {t: v[0] for t, v in modes.items() if len(v) == 1}
        missing = len(modes)-len(fixed)-len(chosen)
        answers = {t: "live" if judge(i, a) else "snap" for i, t, a, _ in chosen}
        records[key] = dict(bits=len(chosen), fixed=len(fixed), remaining=missing,
                            unresolved_before=len(modes)-len(fixed), chosen=[r[0] for r in chosen])
        for default in ("live", "snap", "contact"):
            for budget in range(len(chosen)+1):
                rule = dict(controls[default])
                rule.update(fixed)
                rule.update(list(answers.items())[:budget])
                new[f"{key}_{default}_{budget}"] = rule
                if budget == len(chosen) and default == "live":
                    new[key] = rule
    # Every random question consumes a bit, even if it cannot split this class.
    rows = {row[0]: row for row in tests}
    for seed in range(10):
        order = list(range(n))
        random.Random(560+seed).shuffle(order)
        rule = dict(controls["live"])
        for k, i in enumerate(order[:len(all_free)], 1):
            if i in rows:
                _, t, a, _ = rows[i]
                rule[t] = "live" if judge(i, a) else "snap"
            else:
                judge(i, "")
            new[f"random_{seed}_{k}"] = dict(rule)
    return new, records
