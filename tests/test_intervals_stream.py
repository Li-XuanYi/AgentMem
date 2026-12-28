"""Streaming, admission and perturbation checks without external files."""
import unittest
from itertools import combinations

try:
    import numpy as np
    from experiments.intervals import credit, writer, path, learn, rerank
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy","scipy","scipy.stats"}:
        raise
    raise unittest.SkipTest(f"Interval experiments require {exc.name}") from exc


class ArchiveTest(unittest.TestCase):
    def test_prefix_does_not_resurrect(self):
        state = bytes(writer.HEADER)
        previous = set()
        seen = set()
        w = np.ones(28, dtype=np.float32)
        for t in range(4):
            session = [writer.Turn(10*t+i,t,"case: 正在检查 "+str(i))
                       for i in range(10)]
            state, _ = writer.step(state,session,("fifo",w,None,0),1300)
            self.assertLessEqual(len(state),1300)
            live = list(writer.decode(state))
            self.assertFalse({r.index for r in live} & (seen-previous))
            seen.update(r.index for r in session)
            previous = {r.index for r in live}
            self.assertEqual(live[-1],session[-1])
        self.assertLess(len(live),len(seen))
        with self.assertRaises(ValueError):
            list(writer.decode(state[:-1]))

    def test_physical_cost_and_no_future_dependency(self):
        sessions = [[writer.Turn(t*15+i,t,"mel: " + ("Hello "*(i+1))) for i in range(15)]
                    for t in range(3)]
        game = credit.Game.from_scores(np.eye(45),[{i} for i in range(45)])
        stats = [learn.signals(sum(sessions,[]),game,1300)]
        w = learn.train(stats,[0])["cite"]
        coeff = (w,-w,np.ones(15,np.float32))
        params = ("batch",w,coeff,4)
        first, _ = writer.run(sessions[:2],params,1300)
        previous = bytes(writer.HEADER)
        for batch in sessions[:2]:
            previous,_ = writer.step(previous,batch,params,1300)
        self.assertEqual(first,[t.index for t in writer.decode(previous)])
        for budget in (1300,1600,2500):
            picked,meta = writer.run(sessions,params,budget)
            true_cost = sum(t.size for group in sessions for t in group if t.index in picked)
            self.assertEqual(meta["final"],writer.HEADER+true_cost)
            self.assertLessEqual(meta["peak"],budget)
            self.assertEqual(len(picked),len(set(picked)))

    def test_count_path(self):
        for n in range(2,10):
            for g in range(1,n+1):
                for d in range(n-g+1):
                    for k in (1,3,5):
                        values = path.inclusion(n,g,d,k)
                        expected = []
                        for m in range(n+1):
                            samples = list(combinations(range(n),m))
                            expected.append(np.mean([
                                set(range(g))<=set(s) and len(set(range(g,g+d))&set(s))<=k-g
                                for s in samples]))
                        np.testing.assert_allclose(values,expected)
                        self.assertTrue(np.all(np.diff(values[:values.argmax()+1])>=-1.e-12))
                        self.assertTrue(np.all(np.diff(values[values.argmax():])<=1.e-12))

    def test_marginal_derivative(self):
        n = 14
        for g,d in ((2,6),(1,10),(4,1),(2,10)):
            values = path.inclusion(n,g,d)
            for size in range(n):
                pos,neg = credit.weights(n,[g],[d],[5-g],size)
                self.assertAlmostEqual(values[size+1]-values[size], (g*pos[0]-d*neg[0])/n)

    def test_mixing_with_cache(self):
        lists = {"one":[list(range(10))],"two":[list(range(1,11))]}
        names = [[("s",str(i)) for i in range(52)]]
        packets = [dict(queries=["q"],docs=[str(i) for i in range(52)])]
        pool = [dict(pool=list(range(2,52)))]
        indices,extra = rerank.prepare(lists,packets,names,pool)
        self.assertEqual(len(extra),2)
        result = rerank.rerank(lists,indices,np.arange(52))
        self.assertEqual(result["one"][0][:2],[1,0])
        self.assertEqual(result["two"][0][:2],[1,10])
        for name,rows in result.items():
            self.assertTrue(set(rows[0]) <= set(lists[name][0]))
