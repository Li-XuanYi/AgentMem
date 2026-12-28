"""Local support of a scheduled continuation before the closure phase.

Each random choice ranges over its possible outcomes. This does not establish
that a particular seed can realize the resulting history or schedule.
"""
from dataclasses import replace
from functools import lru_cache

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import generate


class _Fork(Exception):
    """The planner needs one more draw to finish this path."""


class _Draws:
    def __init__(self, path):
        self.path = iter(path)

    def choice(self, options):
        try:
            return next(self.path)
        except StopIteration:
            raise _Fork(options) from None

    def randrange(self, stop):
        # All three pinned planners only compare randrange(stop) to zero.
        if stop not in (2, 4, 8, 12):
            raise ValueError(f"unexpected planner draw: {stop}")
        return self.choice((0, 1))

    def random(self):
        # _detour_event compares a single random() with DETOUR_RATE.
        return self.choice((0.0, 1.0 - 2**-53))


def _outcomes(fn, *args):
    paths = [()]
    while paths:
        path = paths.pop()
        try:
            yield fn(*args, _Draws(path))
        except _Fork as fork:
            paths.extend((*path, value) for value in fork.args[0])


def _normalize(event):
    if event.source is None:
        return replace(event, source=generate.DomainEventSource.EMAIL)
    return event


@lru_cache(maxsize=4096)
def _ordinary(family, config):
    machine = generate.machine_for(family)
    # The pinned supplier, payment and risk planners all discard cursor.
    planned = set(_outcomes(generate.next_normal_event, family, config.registers, 0))
    return frozenset(generate._on_course_event(machine, config, e) for e in planned)


@lru_cache(maxsize=4096)
def _detours(family, config, ordinary):
    machine = generate.machine_for(family)
    # Retain the generator's rule exclusion and within-rule minimum.
    return frozenset(_normalize(e) for e in _outcomes(
        generate._detour_event, machine, config, ordinary) if e is not None)


def possible(case, event) -> bool:
    """Can a non-opening external event occur given a scheduled input today?"""
    family, config = case.family, case.config
    event = _normalize(event)
    try:
        generate.step(generate.machine_for(family), config, event)
    except (TypeError, ValueError):
        return False
    ordinary = _ordinary(family, config)
    if generate.DETOUR_RATE < 1 and any(_normalize(e) == event for e in ordinary):
        return True
    return any(event in _detours(family, config, e) for e in ordinary)
