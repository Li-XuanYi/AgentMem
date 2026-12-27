"""Check the finite certificate separately from the production constraint solver."""

import json
import unittest
from itertools import combinations, product
from pathlib import Path
from random import Random

from experiments.coexist.compiler import Contract, Program, catalogue, solve
from experiments.coexist.study import compile_seen, study
from experiments.coexist.world import ANCHORS, REST, family, tiny


def enumerate_block(d):
    g = family(1)
    rows = [frozenset(range(d*i, d*(i+1))) for i in range(4)]
    result = set()

    def visit():
        u = len(rows)
        if u == g.n:
            result.add(tuple(rows))
            return
        blocked = set().union(*(rows[i] for i, j in g.old if j == u))
        for row in combinations(sorted(set(range(4*d))-blocked), d):
            rows.append(frozenset(row))
            visit()
            rows.pop()

    visit()
    return result


def patterns():
    anchors = tuple(frozenset((2*i, 2*i+1)) for i in range(4))
    yield anchors + tuple(anchors[i] for i in (0, 1, 0, 2, 1, 2))
    for a, b, c in product((0, 1), (2, 3), (4, 5)):
        yield anchors + tuple(map(frozenset, (
            (a, c), (a, b), (b ^ 1, c), (b ^ 1, c ^ 1), (a ^ 1, b), (a ^ 1, c ^ 1))))


class Coexist(unittest.TestCase):
    def test_all_tables_without_probe_assumptions(self):
        g = family(1)
        self.assertEqual(len(enumerate_block(1)), 1)
        expected = set(patterns())
        self.assertEqual(len(expected), 9)
        self.assertEqual(enumerate_block(2), expected)
        for a, b in combinations(expected, 2):
            self.assertGreater(sum(x != y for x, y in zip(a, b)), 1)
        for d in (1, 2):
            output = solve(Contract(g.n, g.old, ()), d, exhaustive=True)
            self.assertEqual({tuple(map(frozenset, row)) for row in output}, enumerate_block(d))

    def test_phase_logic_and_copy_ports(self):
        slot = {**ANCHORS, **dict(zip(REST, range(4, 10)))}
        rows = list(patterns())
        for i, p in enumerate(rows):
            self.assertEqual(p[slot[1]].isdisjoint(p[2]), not i)
            for j, q in enumerate(rows):
                def edge(u, v):
                    return p[slot[u]].isdisjoint(q[slot[v]])
                both = bool(i and j)
                same_a = p[slot[2]] & p[0] == q[slot[2]] & q[0]
                self.assertEqual(edge(2, 7), not both or same_a)
                self.assertEqual(edge(6, 7), not both or not same_a)
                locked = edge(3, 5) and q[slot[3]].isdisjoint(p[slot[5]])
                self.assertEqual(locked, (not i and not j) or
                                 (both and (((i-1) ^ (j-1)) & 3) == 2))

    def test_overlaps_and_relabelling(self):
        constraints = ((0, 1, 2), (0, 3))
        g = family(4, constraints)
        want = {s for n in range(5) for s in combinations(range(4), n)
                if not any(set(edge) <= set(s) for edge in constraints)}
        self.assertEqual(set(catalogue(g, 2)), want)
        self.assertEqual(set(catalogue(family(2, ((0,),)), 2)), {(), (1,)})
        g = tiny()
        ids = list(range(g.n))
        Random(73).shuffle(ids)
        relabel = Contract(g.n, tuple(tuple(sorted((ids[a], ids[b]))) for a, b in g.old),
                           tuple((ids[a], ids[b]) for a, b in g.probes))
        self.assertEqual(set(catalogue(relabel, 2)), set(catalogue(g, 2)))
        self.assertEqual(set(catalogue(relabel, 1)), {()})

    def test_unseen_requests_and_unsafe_updates(self):
        g = tiny()
        old = Contract(g.n, g.old, ())
        for k in range(4):
            for seen in combinations(g.probes, k):
                for program in compile_seen(old, seen).values():
                    for x in range(1, g.n):
                        for u in (0, x):
                            for y, m in enumerate(program.write[u]):
                                self.assertEqual(program.read((0, x), m)[1], y)
        for key, table in catalogue(g, 2).items():
            p = Program(g, table, 0)
            for j, pair in enumerate(g.probes):
                self.assertEqual(p.replace(pair, g.old[0]) is not None, j in key)
                for e, u in enumerate(pair):
                    for y, m in enumerate(p.write[u]):
                        direction = (1-2*e) if j in key else 0
                        self.assertEqual(p.credit(j, m, -1, 0), (direction, y))
                        self.assertEqual(p.read(pair, m), (direction, y))

    def test_archived_study(self):
        path = Path(__file__).resolve().parents[1]/"experiments/coexist/results.json"
        self.assertEqual(json.loads(json.dumps(study())), json.loads(path.read_text("utf-8")))
