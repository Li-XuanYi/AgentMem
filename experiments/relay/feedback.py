"""Use the first learned contact to remeasure its own constituent credits.

The pilot integrates independent simulator trials to obtain their exact
Bernoulli product law. Every observation still counts against the budget.
"""
import json
from math import sqrt

import numpy as np

from agentmem.join import masses
from agentmem.loops import Cohort, link
from agentmem.relay import Concept, Port, Relations

from lab import Pilot, channel, contact, reconstruction, states, strength


class Coupled(Pilot):
    def covariance(self, program, i, j):
        # The policy is the best online arrival coupling. Enumerate its
        # coin paths inside the evaluator, including heterogeneous cohorts.
        pair = link(Cohort(program, i), Cohort(program, j))
        k = len(program)
        u = v = np.zeros(1 << k, int)
        b = np.zeros_like(u)
        for t, step in enumerate(program):
            a = (np.arange(len(u)) >> (k-1-t)) & 1
            alt = a ^ np.asarray(pair.switches[t])[u, v]
            u, v = np.asarray(step)[u, a], np.asarray(step)[v, alt]
            b = 2*b + alt
        hit = (u == i) & (v == j)
        assert np.mean(hit) == pair.cross
        f = self.f.reshape(len(u), -1)
        avg = f.mean(1)
        base = (avg*avg[b]).mean()
        lift = (f[hit]*f[b[hit]]).mean() - (avg[hit]*avg[b[hit]]).mean()
        self.calls += 1
        return (self.moment(base + pair.cross*lift)-self.moment(base)) / pair.cross


def remeasure(pilot, concept):
    # Each round now depends on the timing AND polarity of effects obtained
    # in the previous round. No signed reference is supplied.
    port, _ = concept.compile()
    scale = sqrt(max(pilot.product(port, port), 0.))
    if scale < .1:
        raise OverflowError("reference too weak")
    refined = []
    for t, layer in enumerate(concept.writer):
        m = len(layer)
        rows = np.ones((1, 1), int)
        while len(rows) < m:
            rows = np.block([[rows, rows], [rows, -rows]])
        rows = rows[:, :m]
        values = []
        for signs in rows:
            marks = tuple(tuple(signs) if t == k else (0,)*len(r)
                          for k, r in enumerate(concept.writer))
            values.append(pilot.product(Port(concept.writer, marks), port))
        d = (rows.T @ values) / (len(rows)*scale*np.array(masses(concept.writer[:t])))
        refined.append(tuple(np.clip(d, -1., 1.)))
    return Concept(concept.writer, tuple(refined))


def run(seed, count, *, n=4):
    pilots = []
    first, updated = [], []
    for i in range(5):
        f = channel(n, 4007+5*seed+i)
        pilot = Coupled(f, 307+seed*11+i, count)
        pilots.append(pilot)
        try:
            c = pilot.train(.60, n+2)
            first.append(c)
            updated.append(remeasure(pilot, c))
        except OverflowError:
            return dict(seed=seed, count=count, failure=True,
                        jobs=4*count*sum(p.calls for p in pilots))
    out = dict(seed=seed, count=count, failure=False,
               jobs=4*count*sum(p.calls for p in pilots)+2816)
    for key, concepts in [("initial", first), ("remeasured", updated)]:
        jobs = [(p.f, c.compile()[0]) for p, c in zip(pilots, concepts)]
        rng = np.random.default_rng(203+seed)
        ledger = Relations()
        for ids in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 3, 4)]:
            value = contact([jobs[j] for j in ids], 128, rng)
            if value:
                ledger.add(sum(1<<i for i in ids), int(np.sign(value)))
        errs = [reconstruction(f, c, ledger.read(1<<i))
                for i, ((f, _), c) in enumerate(zip(jobs, concepts))]
        out[key] = dict(errors=errs, full=all(x is not None and x < .15 for x in errs),
                        strength=[strength(f, p) for f, p in jobs])
    return out


if __name__ == "__main__":
    print(json.dumps([run(seed, n) for n in (32768, 524288)
                      for seed in range(16)], indent=1))
