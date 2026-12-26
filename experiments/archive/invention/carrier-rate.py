"""Independent check of the minimax write design for two actions."""
from itertools import combinations, combinations_with_replacement, permutations
import json
from pathlib import Path
import numpy as np


def solve(z, k, n, visible=False):
    D = np.stack((1-z, z), axis=1)
    K = np.array([1-k, k])
    vertices = []
    for i, v in enumerate(z):
        if v == k:
            vertices.append(np.eye(len(z))[i])
        for j, u in enumerate(z):
            if v < k < u:
                p = np.zeros(len(z))
                p[i], p[j] = (u-k)/(u-v), (k-v)/(u-v)
                vertices.append(p)
    V = np.array(vertices)
    assert np.allclose(V@D, K)
    tables = np.array(list(combinations_with_replacement(range(len(V)), n)))
    H = V[tables]
    m = H.mean(axis=1)
    dif = ((H-m[:, None, :])**2).sum(axis=1)
    q = np.divide(dif, m, out=np.zeros_like(m), where=m > 0)
    B = np.einsum('hs,si,sj->hij', q, D, D)
    if visible:
        B = np.array([np.diag(row) for row in q@D])
    # All directions satisfying a.K=1 are a=1+t*v. Find the envelope
    # minimum by bracketing and bisecting a monotone active subgradient.
    v = np.array([-k, 1-k])
    def score(t):
        a = 1+t*v
        val = a@B@a
        slopes = 2*(a@B@v)
        return val, slopes, slopes[val.argmax()]
    L, U = -1., 1.
    for _ in range(60):
        if score(L)[2] <= 0 <= score(U)[2]:
            break
        L *= 2
        U *= 2
    for _ in range(96):
        t = .5*(U+L)
        if score(t)[2] < 0:
            L = t
        else:
            U = t
    a = 1+t*v
    val, slopes, _ = score(t)
    b = val.max()
    chosen = np.flatnonzero(val >= b-1e-9)
    i = chosen[slopes[chosen].argmin()]
    j = chosen[slopes[chosen].argmax()]
    assert slopes[i] <= 1e-7 and slopes[j] >= -1e-7
    alpha = 1. if abs(slopes[i]-slopes[j]) < 1e-10 else np.clip(slopes[j]/(slopes[j]-slopes[i]), 0., 1.)
    mix = [(idx, float(w)) for idx, w in ((i, alpha), (j, 1-alpha)) if w > 1e-10]
    opt = sum(w*B[idx] for idx, w in mix)
    assert np.allclose(opt@a, b*K, atol=1e-7)
    assert np.linalg.eigvalsh(opt-b*np.outer(K,K)).min() > -1e-7
    report = dict(probabilities=z.tolist(), target=k, n=n, visible=visible, vertices=len(V),
                  tables=len(H), b=float(b), direction=a.tolist(),
                  mixture=[(tables[i].tolist(), w) for i,w in mix])
    c = np.ones(2)
    vBv = v@B@v
    single = c@B@c-np.divide((v@B@c)**2,vBv,out=np.zeros_like(vBv),where=vBv>1e-12)
    report['best_single_b'] = max(0.,float(single.max()))
    assert single.max() <= b+1e-7
    if b < 1e-10:
        report.update(risk=None, identifiable=False)
        return report
    F = -np.ones((len(list(combinations(range(n), n//2))), n))
    for idx, subset in enumerate(combinations(range(n), n//2)):
        F[idx, list(subset)] = 1
    Pi = np.array(list(permutations(range(n))))
    moment = np.zeros((len(F), n, 2))
    risk = np.zeros((len(F), n))
    for idx, proba in mix:
        P = H[idx][Pi]
        coef = np.einsum('fx,pxs->fps', F, P)*(n-1)/b/np.where(m[idx]>0, m[idx], 1)
        wa = a[None, :] if visible else (D@a)[:, None]
        w = coef[..., None]*wa
        for power in (1, 2):
            part = np.einsum('pxs,so,fpso->fxo',P,D,w**power,optimize=True)*proba/len(Pi)
            if power == 1:
                moment += part
            else:
                risk += part.sum(axis=2)
    target_risk = n*(n-1)/b
    err = np.max(np.abs(moment-F[..., None]*K))
    delta = np.max(np.abs(risk-target_risk))
    assert err < 1e-7 and delta < 1e-7
    report.update(risk=float(target_risk), identifiable=True, targets=len(F), permutations=len(Pi),
                  max_moment_error=float(err), max_conditional_risk_error=float(delta))
    return report


def walsh(n):
    h = np.ones((1,1))
    while len(h) < n:
        h = np.block([[h,h],[h,-h]])
    h = h[1:]
    count = 0
    for idx in combinations(range(n), n//2):
        f = -np.ones(n)
        f[list(idx)] = 1
        w = ((n-1)/n*(h@f))[:,None]*h
        assert np.allclose(w.mean(axis=0),f)
        assert np.allclose((w*w).mean(axis=0),n-1)
        count += 1
    return dict(n=n, tested=count, versions=len(h), risk=n-1)


if __name__ == '__main__':
    cases = [([.25,.75,.75],.375), ([0.,.2,.6,.9],.37),
             ([0.,.2,.4,.6,1.],.47), ([0.,.4,.6,.8],.4), ([0.,1.],.5),
             ([.05,.375,.525,.75,1.],.733)]
    checks = [solve(np.asarray(z), k, 6, visible) for z,k in cases for visible in (False,True)]
    assert checks[-2]['b'] > checks[-2]['best_single_b'] + 1e-6
    assert not checks[0]['identifiable'] and checks[1]['identifiable']
    assert all(checks[i+1]['b'] >= checks[i]['b']-1e-8 for i in range(0,len(checks),2))
    out = dict(two_actions=checks, walsh=[walsh(n) for n in (2,4,8,16)])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    for c in checks:
        print(c['probabilities'], c['visible'], round(c['b'],6), c['risk'], c['mixture'])
    print(out['walsh'])
