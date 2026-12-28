"""Matched exposure and feedback experiments in a known single context.

Each multinomial trial is one success-on-slate event or a failure. We pool
all failures because only the uncentered successful counts enter the moment.
"""
from itertools import combinations
from math import comb

import numpy as np

from experiments.fragment_index.data import save
from .run import RESULTS

SIZES = (1,2,6)
DESIGNS = {"fixed": (5,), "mixed": (3,4,5)}
BUDGETS = (1200, 12000, 120000, 1200000)
REPLICATES = 256


def masks(k):
    a = np.zeros((comb(10,k),10))
    np.put_along_axis(a, np.array(list(combinations(range(10),k))), 1, axis=1)
    return a


def dictionary(levels, degree):
    s = np.vstack([masks(k) for k in levels])
    t = np.vstack([masks(k) for k in range(1,degree+1)])
    return ((s @ t.T) == t.sum(1)).astype(float)


def distributions(d):
    """Two legal distributions identical on the highest d-1 logged levels."""
    # Compute the multilinear coefficients by subtraction on the Boolean lattice.
    a = np.r_[np.ones(5), -np.ones(5)]
    coeff = {}
    background = []
    for k in range(1,d+1):
        layer = []
        for subset in combinations(range(10),k):
            raw = a[list(subset)].sum()*np.prod([k-i for i in range(7-d,6)])
            lower = sum(coeff[b] for j in range(1,k) for b in combinations(subset,j))
            coeff[subset] = raw-lower
            layer.append(raw-lower)
        background.extend([max(abs(np.asarray(layer)))]*len(layer))
    w = np.array(list(coeff.values()))
    b = np.array(background)
    result = np.stack([b+w,b-w])/b.sum()
    if result.min() < 0 or not np.allclose(result.sum(1), 1):
        raise ValueError("invalid hidden distribution")
    return result


def decoder(levels, fit, k):
    # Within each length every slate is equally likely. Use the probability
    # measure on observables for the minimum-norm least-squares projection.
    x = dictionary(levels,fit)
    scale = np.concatenate([np.full(comb(10,l), 1/np.sqrt(comb(10,l))) for l in levels])
    transform = np.linalg.pinv(x * scale[:,None], rcond=1.e-10)
    return dictionary([k],fit) @ transform * scale


def outcome_law(levels, p, degree):
    f = dictionary(levels,degree) @ p
    chunks = []
    for level, row in zip(levels, np.split(f, np.cumsum([comb(10,l) for l in levels])[:-1])):
        chances = row/comb(10,level)
        chunks.append(np.r_[chances,1-chances.sum()])
    return f, chunks


def experiment():
    rng = np.random.default_rng(530053)
    target = np.vstack([masks(k) for k in SIZES])
    starts = np.cumsum([0]+[comb(10,k) for k in SIZES])
    entries = []
    for design,levels in DESIGNS.items():
        widths = [comb(10,l) for l in levels]
        for fit in (1,2,3):
            transform = np.vstack([decoder(levels,fit,k) for k in SIZES])
            if len(transform) != len(target):
                raise ValueError("target mismatch")
            for degree in (1,2,3,4):
                worlds = distributions(degree)
                truth = dictionary(SIZES,degree) @ worlds.T
                surfaces = dictionary(levels,degree) @ worlds.T
                if degree > len(levels) and not np.allclose(surfaces[:,0],surfaces[:,1]):
                    raise ValueError("worlds should be observationally equivalent")
                for budget in BUDGETS:
                    # Same number of turns, or same number of outcomes as fixed.
                    for cost in (("both",) if design=="fixed" else ("records","bits")):
                        n = budget//sum(levels) if cost!="bits" else budget//(5*len(levels))
                        losses = np.empty((2,REPLICATES,len(SIZES)))
                        pop = np.empty((2,len(SIZES)))
                        for world,p in enumerate(worlds):
                            f, laws = outcome_law(levels,p,degree)
                            logs = np.column_stack([rng.multinomial(n,law,size=REPLICATES)[:,:-1]*size/n
                                                    for law,size in zip(laws,widths)])
                            est = logs @ transform.T
                            population = transform @ f
                            for col,(a,b) in enumerate(zip(starts,starts[1:])):
                                value = truth[a:b,world]
                                # Numerical ties at the population level get a common, deterministic action.
                                chosen = np.argmax(np.round(population[a:b],10))
                                pop[world,col] = value.max()-value[chosen]
                                losses[world,:,col] = value.max()-value[np.argmax(est[:,a:b],axis=1)]
                        entries.append(dict(design=design,fit=fit,degree=degree,cost=cost,
                                            records=n*sum(levels),bits=n*len(levels),
                                            mean=losses.mean((0,1)).tolist(),
                                            se=(losses.mean(0).std(0,ddof=1)/np.sqrt(REPLICATES)).tolist(),
                                            population=pop.mean(0).tolist()))
    return dict(sizes=SIZES,replicates=REPLICATES,seed=530053,rows=entries)


if __name__ == "__main__":
    save(RESULTS/"controlled.json",experiment())
