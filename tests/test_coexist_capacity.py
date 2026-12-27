import unittest

from experiments.coexist.capacity import ReferenceFlag, bytes_for, control, nine_columns
from experiments.coexist.compiler import solve
from experiments.coexist.world import family, tiny


class Capacity(unittest.TestCase):
    def test_uniform_extension(self):
        local = nine_columns()
        g = family(5, ((0,), (1, 2), (1, 3, 4), (2, 3, 4)))
        rows = [local[x] for x in (0, 4, 8, 9)] + [
            local[x] for x in (1, 2, 3, 5, 6, 7)]*((g.n-4)//6)
        for i, j in g.old + g.probes:
            self.assertTrue(set(rows[i]).isdisjoint(rows[j]))
        self.assertEqual(len(set(sum(rows, ()))), 9)

    def test_extra_live_states(self):
        g = tiny()
        p = ReferenceFlag(solve(g, 1), 0)
        for pair in g.old + g.probes:
            for i, x in enumerate(pair):
                for y, m in enumerate(p.write[x]):
                    self.assertEqual(p.read(pair, p.advance[m]), (1-2*i, y ^ 1))
        self.assertAlmostEqual(control(), .7)
        self.assertEqual(bytes_for(1), (24, 14))
        self.assertEqual(bytes_for(1024), (536, 566))
