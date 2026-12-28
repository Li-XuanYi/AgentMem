"""Old-task teachers. They are never used to update a held memory."""
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.stats import hypergeom


@dataclass
class Game:
    required: np.ndarray
    blockers: np.ndarray
    room: np.ndarray

    @classmethod
    def from_scores(cls, scores, support, k=5):
        order = np.argsort(-scores, axis=1, kind="stable")
        rank = order.argsort(axis=1)
        gold = np.zeros_like(scores, dtype=bool)
        for row,ids in zip(gold,support,strict=True):
            row[list(ids)] = True
        if not gold.any(1).all():
            raise ValueError("empty support")
        worst = (rank*gold).max(1)
        return cls(gold, (rank<worst[:,None]) & ~gold, k-gold.sum(1))

    def state(self, stored):
        return (self.required.sum(1)-self.required[:,stored].sum(1),
                self.blockers[:,stored].sum(1)-self.room)

    def value(self, stored):
        miss,excess = self.state(stored)
        return (miss==0) & (excess<=0)

    def marginals(self, m):
        """Credit for adding each record to a random m-subset of all the others."""
        s = self.required.sum(1)
        d = self.blockers.sum(1)
        pos,neg = weights(self.required.shape[1],s,d,self.room,m)
        return pos @ self.required, neg @ self.blockers

    def sample(self, m, trials=32, seed=54):
        """Unbiased estimates at representative records of each exchangeable type."""
        r = np.random.default_rng(seed)
        n = self.required.shape[1]
        pos,neg = np.zeros((2,len(self.room)))
        for i,(s,d,b) in enumerate(zip(self.required.sum(1),self.blockers.sum(1),self.room)):
            if b<0:
                continue
            other = n-s-d
            rows = r.multivariate_hypergeometric([s-1,d,other], m, trials)
            pos[i] = np.mean((rows[:,0]==s-1)&(rows[:,1]<=b))
            if d:
                rows = r.multivariate_hypergeometric([s,d-1,other], m, trials)
                neg[i] = np.mean((rows[:,0]==s)&(rows[:,1]==b))
        return pos @ self.required, neg @ self.blockers

    def shapley(self):
        """Uniform size weighting. Only the relative order of G and D matters."""
        s = self.required.sum(1)
        d = self.blockers.sum(1)
        pos,neg = np.zeros((2,len(s)))
        for i,(a,b,room) in enumerate(zip(s,d,self.room)):
            if room<0:
                continue
            # Specified requirement is last among G, after j blockers.
            pos[i] = sum(comb(int(a-1+j),int(j))
                         for j in range(min(b,room)+1)) / (a*comb(int(a+b),int(a)))
            # Efficiency recovers total blocker credit for a given question.
            if b:
                neg[i] = (a*pos[i]-int(b<=room))/b
        return pos @ self.required, neg @ self.blockers

    def exchanges(self, stored, incoming):
        """Exact joint changes by four outer products per question.

        Rows are absent candidates, columns are present records. Labels are
        differences in number of successful questions. Counts are separate for
        two-edit rescues and redundant damage (either edit alone would fail).
        """
        miss,over = self.state(stored)
        def value(g=0,d=0):
            return ((miss-g==0)&(over+d<=0)).astype(float)
        base = value()
        edits = ((1,0),(0,1))
        left = [v[:,incoming].astype(float) for v in (self.required,self.blockers)]
        right = [v[:,stored].astype(float) for v in (self.required,self.blockers)]
        plus = [value(g,d)-base for g,d in edits]
        minus = [value(-g,-d)-base for g,d in edits]
        add = sum(delta @ design for delta,design in zip(plus,left))
        drop = sum(delta @ design for delta,design in zip(minus,right))
        interaction = np.zeros((len(incoming),len(stored)))
        rescue, redundant = np.zeros((2,*interaction.shape))
        for a,(g,d) in enumerate(edits):
            for b,(h,e) in enumerate(edits):
                effect = value(g-h,d-e)-base
                delta = effect-plus[a]-minus[b]
                joint = (effect==1)&(plus[a]==0)&(minus[b]==0)
                harm = (effect==-1)&(plus[a]==-1)&(minus[b]==-1)
                for weight,out in ((delta,interaction),(joint,rescue),(harm,redundant)):
                    nz = weight!=0
                    if nz.any():
                        out += (left[a][nz]*weight[nz,None]).T @ right[b][nz]
        return add,drop,interaction,rescue,redundant


def weights(n,s,d,room,m):
    """First include the necessary records, then count interfering records."""
    s,d,room = map(np.asarray,(s,d,room))
    if not 0<=m<n:
        raise ValueError("invalid background size")
    def contains(j):
        return np.array([comb(m,int(i))/comb(n-1,int(i)) if 0<=i<=m else 0. for i in j])
    pos = contains(s-1)
    neg = contains(s)
    for signal,needed,remaining,positive in ((pos,s-1,d,True),(neg,s,d-1,False)):
        signal[(room<0)|(remaining<0)] = 0
        ok = (signal>0)&(n-1-needed>0)
        fn = hypergeom.cdf if positive else hypergeom.pmf
        signal[ok] *= fn(room[ok], n-1-needed[ok], remaining[ok], m-needed[ok])
        if not positive:
            signal[(n-1==needed)&(room!=0)] = 0
    return pos,neg
