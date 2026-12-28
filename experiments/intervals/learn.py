"""Fit compact heads on old dialogues. No cross-fold sharing of learned features."""
from collections import Counter
import numpy as np

from .writer import Live, RIDGE, capacity, options, run


def head(gram, rhs):
    return np.linalg.solve(gram + RIDGE*np.eye(len(gram)),rhs).astype(np.float32)


def signals(turns, game, budget):
    live = Live(turns)
    n = len(turns)
    m = int(np.clip(capacity(budget)/live.sizes.mean() if budget else capacity(budget),0,n-1))
    pos,neg = game.marginals(m)
    spos,sneg = game.sample(m)
    sha,shb = game.shapley()
    loo,bad = game.marginals(n-1)
    count = game.required.sum(0)
    targets = dict(cite=count,binary=(count>0),A=pos-neg,positive=pos,
                   sampled=spos-sneg,shapley=sha-shb,delete=loo-bad)
    return live.x.T @ live.x,{k:live.x.T @ v for k,v in targets.items()},m


def train(stats, subset, only=None):
    gram = sum(stats[i][0] for i in subset)
    return {name:head(gram,sum(stats[i][1][name] for i in subset))
            for name in (only or stats[subset[0]][1])}


class Fit:
    """Accumulate sufficient statistics on old prefix decisions only."""
    def __init__(self):
        self.n = 0
        self.rng = np.random.default_rng(54)
        self.count = Counter()

    def observe(self, game, live,keep,outs,remaining,budget):
        if not len(keep) or not len(outs):
            return
        i,j,a,b,links = options(live,keep,outs,remaining,budget)
        if not len(i):
            return
        add,drop,rescue_term,repair,harm = game.exchanges(live.ids[keep],live.ids[outs])
        first = add[i]+drop[j]
        residual = rescue_term[i,j]
        net = first+residual
        x = np.column_stack((live.x[a],live.x[b],links))
        d = live.x.shape[1]
        if not self.n:
            self.d = d
            self.gram = np.zeros((x.shape[1],x.shape[1]))
            self.rhs = np.zeros((x.shape[1],5))
        self.n += len(x)
        self.gram += x.T @ x
        self.rhs += x.T @ np.column_stack((add[i],drop[j],residual,
                                             self.rng.permutation(residual),net))
        self.count.update(legal=len(i),joint=int(repair[i,j].sum()),redundant=int(harm[i,j].sum()),
                          nonzero=int(np.count_nonzero(residual)),positive=int((net>0).sum()),
                          silent=int(((add[i]==0)&(drop[j]==0)&(net>0)).sum()))

    def fit(self):
        d = self.d
        g,r = self.gram,self.rhs
        left = head(g[:d,:d], r[:d,0])
        right = head(g[d:2*d,d:2*d], r[d:2*d,1])
        link = head(g[2*d:,2*d:],r[2*d:,2])
        perm = head(g[2*d:,2*d:],r[2*d:,3])
        direct = head(g,r[:,4])
        return dict(C=(left,right,link),add=(left,right,np.zeros_like(link)),
                    direct=tuple(np.split(direct,[d,2*d])),shuffle=(left,right,perm))


def fit_fold(sessions, games, stats, held, budget):
    past = [g for g in range(len(games)) if g!=held]
    models = train(stats,past)
    fit = Fit()
    for g in past:
        w = train(stats,[t for t in past if t!=g],only=("cite",))["cite"]
        def observe(live,keep,outs,remaining,changes):
            fit.observe(games[g],live,keep,outs,remaining,budget)
        run(sessions[g], ("cite",w,None,0),budget,observe)
    coeff = fit.fit()
    models.update({k:models["cite"] for k in ("raw","fifo","short","random")})
    policies = {k:(k,model,None,0) for k,model in models.items()}
    policies.update({k:(k,models["cite"],params,1) for k,params in coeff.items()})
    policies["batch"] = ("batch",models["cite"],coeff["C"],4)
    return policies,dict(fit.count)
