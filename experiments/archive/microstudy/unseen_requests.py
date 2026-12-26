"""Finite observation model for the value of historical code, not an agent benchmark.

A historical edit changes exactly one of two independent service choices per
request class. All current implementations are AB. The candidate is AC.
Full task spec, source, or an exact edit table may be stronger than observations.
"""
from itertools import product


def before(rule, key):
    # 0 is the only class observed when saving the handoff.
    if not key or rule[key - 1] == 0:
        return frozenset("DB")
    return frozenset("AC")


def after(_key):
    return frozenset("AB")


def candidate(_key):
    return frozenset("AC")


def decide(old, new, seen):
    minus, plus = old - new, new - old
    if not minus or not plus:
        return "review"
    projection = seen & (minus | plus)
    if projection == plus:
        return "keep"
    if projection == minus:
        return "reopen"
    return "review"


def oracle(rule, key):
    # Task specifies preserving the unrelated channel. No call to classify,
    # no classifier scores or traced endpoint outputs are used here.
    target = ("A", "B")
    actual = ("A", "C")
    relevant_channel = rule[key - 1]
    return "keep" if actual[relevant_channel] == target[relevant_channel] else "reopen"


def check(m):
    # The units here are symbolic request classes and labels, not source bytes.
    observations = {}
    decisions = set()
    replay_ok = 0
    for rule in product((0, 1), repeat=m):
        decisions.add(tuple(oracle(rule, k) for k in range(1, m + 1)))
        for k in range(1, m + 1):
            answer = oracle(rule, k)
            key = (before(rule, 0), after(0), k, after(k), candidate(k))
            counts = observations.setdefault(key, {"keep": 0, "reopen": 0})
            counts[answer] += 1
            replay_ok += decide(before(rule, k), after(k), candidate(k)) == answer
    total = m * (2 ** m)
    best = sum(max(counts.values()) for counts in observations.values())
    assert len(decisions) == 2 ** m
    assert 2 * best == total and replay_ok == total
    print(f"{m} unseen classes: {len(decisions)} answer vectors, "
          f"restricted best={best}/{total}, symbolic replay={replay_ok}/{total}")


if __name__ == "__main__":
    for size in (1, 2, 4, 8):
        check(size)
