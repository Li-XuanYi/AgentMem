"""Descriptive random-admission curves. They never enter policy fitting."""
from math import comb
from collections import Counter
import numpy as np
from scipy.stats import hypergeom

from .run import corpus, REPORTS
from experiments.fragment_index.data import save


def inclusion(n,g,d,k=5):
    """Uniform m-subset coverage for every m. Purely a count model."""
    m = np.arange(n+1)
    values = np.zeros(n+1)
    if g>k:
        return values
    mass = np.array([comb(i,g)/comb(n,g) for i in range(g,n+1)])
    if d>k-g:
        mass *= hypergeom.cdf(k-g,n-g,d,m[g:]-g)
    values[g:] = mass
    return values


def main():
    _,_,games = corpus()
    out = []
    for game in games:
        n = game.required.shape[1]
        types = Counter((int(g),int(d)) for g,d in zip(game.required.sum(1),
                                                        game.blockers.sum(1)))
        mean = np.zeros(n+1)
        rows = []
        for (g,d),count in sorted(types.items()):
            curve = inclusion(n,g,d)
            t = int(curve.argmax())
            if np.min(np.diff(curve[:t+1]),initial=0)<-1e-11 or np.max(
                    np.diff(curve[t:]),initial=0)>1e-11:
                raise AssertionError("non-unimodal count curve")
            mean += count*curve
            ever = 0. if g>5 else comb(min(5,g+d),g)/comb(g+d,g)
            if curve[t]>ever+1.e-12:
                raise AssertionError("peak exceeds lifetime probability")
            rows.append(dict(g=g,d=d,count=count,peak=t,max=float(curve[t]),ever=ever))
        out.append(dict(n=n,questions=sum(types.values()),best=int(mean.argmax()),
                        best_expected=float(mean.max()),full=int(round(mean[-1])),groups=rows,
                        curve=(mean/sum(types.values())).round(8).tolist()))
    save(REPORTS/"paths.json",out)


if __name__=="__main__":
    main()
