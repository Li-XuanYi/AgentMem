"""Small exact checks and scaling experiments for delayed credit.
No user data, no generation models. Integer states and arbitrary signed readout.
"""
from collections import Counter
from itertools import product, permutations
from math import sqrt, exp, pi, comb, prod, inf
from fractions import Fraction as F
from bisect import bisect_left
from credit_path import Path
import json
import numpy as np
from scipy.special import betaln, gammaln, logsumexp
from scipy.stats import binom

def prob(a,k,t):
    # Probability of one particular binary mask under Beta(a,1).
    if a==inf:
        return float(t==k)
    return exp(np.log(a)+betaln(a+k,1+t-k))

def mass(c,k,t):
    # One particular mask, under the proposal Beta(c-1/2,1/2).
    return exp(betaln(c-.5+k,.5+t-k)-betaln(c-.5,.5))

def posterior(alpha,A,g,c):
    """Density already integrated out, one mask supports ANY query."""
    n,k=len(A),sum(A)
    q = sum(mass(j,k,n) for j in c)/len(c)
    return np.array([(1 if b else -1)*g*prob(alpha,k-b,n-1)/q for b in A])

def read(a):
    s=0
    for k,b in enumerate(a):
        if b:
            s=[(s+1)%3,0,2-s,1,(s+2)%3,s%2][k]
    return (0.1,-1.,.7)[s]

def validate():
    n=6
    errors=[]
    for alpha in (1.,1.3,2.,6.,40.,inf):
        exact=np.zeros(n)
        sample=np.zeros(n)
        c=[1,2,4,8]
        for mask in product((0,1),repeat=n):
            q=sum(mass(j,sum(mask),n) for j in c)/len(c)
            sample += q*posterior(alpha,mask,read(mask),c)
        for i in range(n):
            for m in product((0,1),repeat=n-1):
                lo=m[:i]+(0,)+m[i:]
                hi=m[:i]+(1,)+m[i:]
                exact[i] += prob(alpha,sum(m),n-1)*(read(hi)-read(lo))
        errors.append(float(max(abs(sample-exact))))
    assert max(errors)<2e-13
    return errors

def arbitrary_law():
    n=6
    ans=[]
    for mix in [[(0.,1.)],[(1.,1.)],[(.01,.2),(.8,.5),(1.,.3)],[(.5,1.)]]:
        truth=np.zeros(n)
        estimate=np.zeros(n)
        second = 0.
        scale=sum(w/sqrt(p*(1-p)+1/n) for p,w in mix)
        for p,w in mix:
            h=w/sqrt(p*(1-p)+1/n)/scale
            q=max(1/n,min(1-1/n,p))
            for mask in product((0,1),repeat=n):
                k=sum(mask)
                y=read(mask)
                d=np.zeros(n)
                for i,b in enumerate(mask):
                    exact=p**(k-b)*(1-p)**(n-1-k+b)
                    truth[i] += w*(2*b-1)*y*exact
                    d[i] = (w/h)*(2*b-1)*y*exact/(q**k*(1-q)**(n-k))
                pm=h*q**k*(1-q)**(n-k)
                estimate+=pm*d
                second+=pm*(d@d)
        err=float(max(abs(truth-estimate)))
        assert err<2e-13
        ans.append({"mixture":mix,"error":err,"relative_second":second/(n*scale**2)})
    return ans

def norm(a,n,proposals):
    # Exact E||h||^2 for any game with |g|=1 under an equal proposal mixture.
    k=np.arange(n+1,dtype=float)
    den=logsumexp([betaln(j-.5+k,.5+n-k)-betaln(j-.5,.5) for j in proposals],axis=0)-np.log(len(proposals))
    logsize=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
    def term(b):
        s=k-b
        count=k if b else n-k
        ok=count>0
        if a==inf:
            ok &= (s==n-1)
        logw=np.log(a)+betaln(a+s[ok],n-s[ok]) if a!=inf else 0
        return sum(np.exp(logsize[ok]+np.log(count[ok])+2*logw-den[ok]))
    return term(0)+term(1)

def hard_instance(n):
    # n is even. Shapley of a positive sign edit by a uniformly random
    # predecessor count r, then a hypergeometric choice among other signs.
    from scipy.stats import hypergeom
    r=np.arange(n)
    gain=hypergeom.pmf(r//2,n-1,n//2-1,r)
    return float(gain.mean())

def scaling():
    result=[]
    for n in (16,64,256,1024,4096):
        ladder=[2**j for j in range(n.bit_length())]
        row={"t":n,"positive_shapley":hard_instance(n),"positive_remove_one":1.}
        for a in (1,4,16,inf):
            best=norm(a,n,[min(a,n)])
            multi=norm(a,n,ladder)
            row[str(a)]={"tuned":best,"shared":multi,"tuned_normalized":best/(n*min(a,n))}
        result.append(row)
    return result


def gradients():
    # Direct quadrature over p and the stochastic transition law vs
    # exact enumeration of shared uniforms and every chronological coalition.
    maps=[[1,0,0],[2,2,1],[0,1,1],[2,0,2]]
    features=[[1,-.4,.7],[-1,.4,1.3],[.3,.6,-1.1],[1.2,-.7,.1]]
    score=[.4,-1.,.8]
    n=len(maps)
    def q(theta,i,s):
        return 1/(1+exp(-theta*features[i][s]))
    def objective(theta):
        out=np.zeros(2)
        nodes,w=np.polynomial.legendre.leggauss(n+1)
        for p,m in zip((nodes+1)/2,w/2):
            state=np.array([1.,0,0])
            for i in range(n):
                nxt=np.zeros(3)
                for s,r in enumerate(state):
                    b=p*q(theta,i,s)
                    nxt[s]+=r*(1-b)
                    nxt[maps[i][s]]+=r*b
                state=nxt
                out+=m*np.array([1/p,2])*(state@score-score[0])
        return out
    th=.37
    tol=1e-5
    central=(objective(th+tol)-objective(th-tol))/(2*tol)
    def values(i):
        ends=sorted(set([0.,1.]+[q(th,i,s) for s in range(3)]))
        return [((x+y)/2,y-x) for x,y in zip(ends,ends[1:])]
    obs=np.zeros(2)
    orders=list(permutations(range(n)))
    for u in product(*(values(i) for i in range(n))):
        prob=prod(v[1] for v in u)/len(orders)
        for perm in orders:
            path=Path(0)
            for i,r in enumerate(perm):
                s=path.states[bisect_left(path.cuts,r)]
                z=(1-q(th,i,s))*features[i][s]
                path.apply(lambda x:maps[i][x] if u[i][0]<q(th,i,x) else x,r,(r,z))
                for (rank,z0),d in path.credit(score.__getitem__).items():
                    obs+=prob*z0*d*np.array([1.,2*(rank+1)/(n+1)])
    err=np.abs(central-obs)
    assert max(err)<1e-8
    return dict(exact=obs.tolist(),derivative=central.tolist(),error=err.tolist(),
                sign_example={"uniform":.25*(1-.9),"dense":.25*(1-1.8*2/3),"endpoint":.25*(1-1.8)})

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(dict(gradient=gradients(),posterior=validate(),law=arbitrary_law(),scaling=scaling()),indent=2))
