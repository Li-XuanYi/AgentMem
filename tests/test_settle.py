from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from agentmem.promises import learn
from agentmem.settle import Rolling, compile_slots


class ProtectedMemory(TestCase):
    def test_every_three_step_binary_effect(self):
        for values in product((-1, 1), repeat=8):
            target = {h: () for n in range(3) for h in product((0, 1), repeat=n)}
            target.update({w: (v,) for w, v in zip(product((0, 1), repeat=3), values)})
            for starts in [1, 4]:
                p = learn(target, starts)
                for h in product((0, 1), repeat=3):
                    frontier = set(range(p.margin, p.margin+starts))
                    for t, x in enumerate(h):
                        nxt = set()
                        for s in frontier:
                            a, b = p.endpoints(t, s, x)
                            self.assertTrue(0 <= a <= s <= b < p.width)
                            self.assertEqual(p.label(t+1, a), p.label(t+1, b))
                            if a != b:
                                prob = Fraction(s*s-a*a, b*b-a*a)
                                self.assertEqual(prob*b*b+(1-prob)*a*a, s*s)
                            nxt.update((a, b))
                        frontier = nxt
                    self.assertEqual({p.read(3, s) for s in frontier}, {target[h]})

    def test_expiry(self):
        for n in range(1, 10):
            for w in range(1, min(n, 2)+1):
                ends = [min(n-1, t+w-1) for t in range(n)]
                self.assertEqual(compile_slots(ends, starts=3).width, Rolling(n, w, 3).width)
        with self.assertRaises(ValueError):
            compile_slots([3])

    def test_long_stream(self):
        rng = Random(67)
        p = Rolling(65536, 7, 32)
        current = p.margin+5
        recent = ()
        for t in range(p.horizon):
            x = rng.choice((-1, 1))
            a, b = p.pair(t, current, x)
            self.assertTrue(0 <= a <= current <= b < p.width)
            current = p.write(t, current, x, rng.randrange)
            recent = (*recent[-6:], x)
            self.assertEqual(p.read(t+1, current), recent)
