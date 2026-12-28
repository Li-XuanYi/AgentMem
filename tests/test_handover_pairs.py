"""Synthetic J1 fixtures. No upstream package or evaluation data needed."""
import json
import unittest
from dataclasses import dataclass, replace

from experiments.handover.witnesses import _analyze, _json, _maximum_clique


@dataclass(frozen=True)
class Registers:
    version: int


@dataclass(frozen=True)
class Config:
    registers: Registers
    location: int = 0


@dataclass(frozen=True)
class Case:
    config: Config

    def public(self, day):
        return day, self.config.location, self.report(day)

    def report(self, day):
        return self.config.registers.version if self.config.location == 1 else 0


class Source:
    class Situation:
        RESOLVED = 2

    @staticmethod
    def receive(case, day, event):
        v = case.config.registers.version
        if event == "only1" and v != 1:
            raise ValueError
        if event == "action":
            return case, v
        if event == "show":
            return Case(replace(case.config, location=1)), None
        return case, None

    @staticmethod
    def chase(case, day):
        return case, case.config.registers.version if day == 14 else None


def run_pairs(*entries, day=11):
    records = [(i, {"a": {day: Case(Config(Registers(v)))}}, {"a": events})
               for i, (v, events) in enumerate(entries)]
    result = _analyze(records, Source)
    json.dumps(result)
    return result


class TestPairs(unittest.TestCase):
    def test_frozen_sets_serialize_deterministically(self):
        raw = dict(waiting_on=frozenset(("review", "audit")),
                   invalidated=frozenset((3, 1, 12)), empty=frozenset())
        self.assertEqual(json.loads(json.dumps(_json(raw))),
                         dict(waiting_on=["audit", "review"], invalidated=[1, 3, 12], empty=[]))

    def test_shared_prefix_ignores_later_difference(self):
        out = run_pairs(*[(i, {13: ("noop", "action"), 14: (i,)}) for i in (1, 1, 2, 3)])
        self.assertEqual(out["candidate_pairs"], 5)
        for view in ("natural", "replay"):
            r = out[view]
            self.assertEqual((r["pairs"], r["case_days"], r["edges"]), (5, 4, 3))
            self.assertEqual((r["clique_size"], r["bits"]), (3, 2))
            self.assertEqual(r["shortest"]["event_index"], 2)
            self.assertEqual(r["shortest"]["inputs"], [[], ["noop", "action"]])
            self.assertEqual(len(r["clique"]["edges"]), 3)

    def test_distinct_tapes_and_independent_timer(self):
        out = run_pairs((1, {12: ("show",)}), (2, {}))
        self.assertEqual(out["natural"]["pairs"], 0)
        self.assertEqual(out["replay"]["types"], {"report": 1})
        self.assertEqual(out["replay"]["longest"]["kind"], "timer")
        self.assertEqual(out["replay"]["longest"]["inputs"], [[], [], []])

    def test_illegal_day_and_truncated_future(self):
        r = run_pairs((1, {12: ("action", "only1")}), (2, {}))
        self.assertEqual(r["replay"]["shortest"]["kind"], "timer")
        r = run_pairs((1, {}), (2, {}), day=14)
        self.assertEqual(r["replay"]["pairs"], 0)
        self.assertEqual(r["replay"]["bits"], 0)

    def test_chain_is_not_clique(self):
        self.assertEqual(len(_maximum_clique({1: {2}, 2: {1, 3}, 3: {2}})), 2)
