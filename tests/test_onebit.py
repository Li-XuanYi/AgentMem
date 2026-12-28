"""Synthetic checks. No model, annotation, datasets or network required."""
from itertools import combinations
from math import comb
import unittest

try:
    import numpy as np
    from scipy.optimize import approx_fprime
    from experiments.onebit import model as m
    from experiments.onebit import controlled, check
    from experiments.onebit.features import candidates
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy"}:
        raise
    raise unittest.SkipTest(f"One-bit studies require {exc.name}") from exc


def possible():
    rows = np.zeros((comb(12,5),12))
    np.put_along_axis(rows, np.array(list(combinations(range(12),5))), 1, axis=1)
    return rows[:, :10]


class Credit(unittest.TestCase):
    def test_moments_and_centering(self):
        mask = possible()
        self.assertEqual(np.bincount(mask.sum(1).astype(int))[3:].tolist(), [120,420,252])
        for count in range(1,7):
            hit = mask[:, :count].sum(1) == count
            u, v = m.contrasts(mask, hit)
            required = np.arange(10) < count
            both = (m.I < count) & (m.J < count)
            np.testing.assert_allclose(u.sum(0), required*(comb(11-count, 5-count)
                                       if count <= 5 else 0), atol=1e-10)
            np.testing.assert_allclose(v.sum(0), both*(comb(10-count, 5-count)
                                       if count <= 5 else 0), atol=1e-10)
            a, b = m.contrasts(mask, hit, flat=True)
            np.testing.assert_allclose(u-u.mean(1,keepdims=True), a, atol=1e-12)
            coeff = (hit-.15)*(mask.sum(1)/10-(5-mask.sum(1))/2)
            diff = v-b-coeff[:, None]*(mask @ m.INCIDENCE.T)
            self.assertLess(abs(diff-diff.mean(1, keepdims=True)).max(), 1e-12)

    def test_inverse_and_higher_order_bias(self):
        mask = possible()
        for count in (1, 2, 3):
            u, v = m.contrasts(mask, mask[:, :count].sum(1) == count)
            a, b = m.inverse(u.sum(0, keepdims=True), v.sum(0, keepdims=True))
            _, x, p = m.menu(5)
            value = (a @ x.T + b @ p.T).ravel()
            h = x[:, :count].sum(1).astype(int)
            expected = 210.*(h==count) if count < 3 else np.array([0,-35,8.75,131.25])[h]
            np.testing.assert_allclose(value, expected, atol=1e-9)

    def test_identification_ranks(self):
        blocks = [np.column_stack(m.menu(k)[1:]) for k in (3,4,5)]
        self.assertEqual(np.linalg.matrix_rank(blocks[-1]),45)
        self.assertEqual(np.linalg.matrix_rank(np.concatenate(blocks[1:])),55)
        for i in range(3):
            triples = np.array(list(combinations(range(10),3)))
            prod = blocks[i][:,:10][:,triples].prod(2)
            blocks[i] = np.column_stack((blocks[i],prod))
        self.assertEqual(np.linalg.matrix_rank(np.concatenate(blocks)),175)

    def test_fixed_size_opposite_choices(self):
        a = np.arange(10)-4.5
        pair = -(a @ m.INCIDENCE.T)/4
        for k in (2,3,4,5,6):
            _, x, p = m.menu(k)
            np.testing.assert_allclose(x@a+p@pair, (x@a)*(5-k)/4)

    def test_one_mask_per_log(self):
        mask = m.draw(100,53)
        fixed = m.draw(100,53,True)
        self.assertTrue(np.all(mask<=fixed))
        self.assertTrue(np.all(fixed.sum(1)==5))
        self.assertTrue(np.all(mask.sum(1)>=3))

    def test_analytic_gradient(self):
        rng = np.random.default_rng(90)
        x = rng.normal(size=(16,10,4))
        p = rng.normal(size=(16,45,3))
        z = rng.normal(size=(16,10))
        mask = m.draw(16, 3)
        for mode, d in (("point",5), ("product",6), ("pair",9)):
            event = m.events(mask, np.arange(16)%2, mode)
            w = rng.normal(size=d)
            args = x,p,z,event,mode
            grad = m.likelihood(w,*args)[1]
            numerical = approx_fprime(w, lambda a:m.likelihood(a,*args)[0], 1.e-7)
            np.testing.assert_allclose(grad, numerical, atol=5.e-6)

    def test_joint_top_five_with_distinct_records(self):
        rng = np.random.default_rng(2026)
        s = rng.normal(size=10)
        p = rng.normal(size=45)
        weights = dict(zip(zip(m.I,m.J),p))
        pred, = m.optimize(s[None,:],p[None,:])
        def value(c):
            return s[list(c)].sum() + sum(weights[e] for e in combinations(c,2))
        self.assertEqual(tuple(pred),max(combinations(range(10),5),key=value))

    def test_same_session_fill(self):
        pool = [8,2,5,4,11,1,6,10,3,7,9,0]
        groups = [0]*8+[1]*4
        chosen = candidates(pool, groups)
        self.assertEqual(chosen.tolist(), pool[:8]+[9,3])

    def test_controlled_joint_identification(self):
        for degree in (1,2,3,4):
            pair = controlled.distributions(degree)
            for levels in ((5,), (3,4,5)):
                design = controlled.dictionary(levels, degree)
                means = design @ pair.T
                self.assertEqual(np.allclose(means[:,0], means[:,1]), degree>len(levels))
                if degree <= len(levels):
                    for k in (1,2,6):
                        expect = controlled.dictionary((k,), degree)
                        estimated = controlled.decoder(levels,degree,k) @ design
                        np.testing.assert_allclose(estimated,expect,atol=1.e-10,rtol=0)

    def test_bytes_and_no_match_projection(self):
        rng = np.random.default_rng(3)
        singles = rng.uniform(.01,.05,size=(6,10))
        pairs = rng.uniform(.01,.05,size=(6,45))
        costs = rng.integers(20,200,size=(6,10))
        limit = costs[:,:5].sum(1)+4
        scores = {"cross":(singles,None),"contrast":((singles,pairs),(singles,pairs))}
        orders = check.choices(scores,5,costs,limit)
        np.testing.assert_array_equal(orders["cross"],orders["contrast"])
        actual = np.take_along_axis(costs,orders["cross"],axis=1).sum(1)+4
        self.assertTrue(np.all(actual<=limit))


if __name__ == "__main__":
    unittest.main()
