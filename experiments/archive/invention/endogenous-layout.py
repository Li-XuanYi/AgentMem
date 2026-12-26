"""Exhaustive equal-size layout test. Exact support/rank arithmetic, numerical design with certificates."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import json
import numpy as np
from scipy.optimize import minimize, nnls

def cross(a,b):
    return a[0]*b[1]-a[1]*b[0]

def vertices(P):
    # Every point nonzero, origin never lies on a two-point line.
    assert all(cross(a,b)!=0 for a,b in combinations(P,2))
    V=[]
    for i,j,k in combinations(range(5),3):
        a,b,c=P[i],P[j],P[k]
        v=[F(0)]*5
        v[i],v[j],v[k]=cross(b,c),cross(c,a),cross(a,b)
        if min(v)<0<max(v):continue
        s=sum(v)
        V.append(tuple(F(t,s) for t in v))
    return V

def contains(P,I):
    # Compare in affine coordinates (1,x,y). No two rows suffice.
    for i,j,k in combinations(I,3):
        a,b,c=P[i],P[j],P[k]
        if cross(b,c)+cross(c,a)+cross(a,b)!=0:return True
    return False

def status(P,V):
    cols=list(zip(*V))
    M=[s for s,p in enumerate(cols) if max(p)>min(p)]
    E=[s for s in M if min(cols[s])==0]
    if not contains(P,M):return 0
    return 2 if contains(P,E) else 1

def coeff(V):
    return [[(r-s)**2/(r+s) if r+s else F(0) for r,s in zip(u,v)] for u,v in combinations(V,2)]

def certificate(P,V):
    # n=2 dual is min of upper envelope of weighted sums of (1+t.x)^2.
    W=coeff(V)
    A=np.array(W,float)
    X=np.array(P,float)/[25.,1.]
    fun=lambda z:A@(1+X@z[:2])**2
    jac=lambda z:2*A@((1+X@z[:2])[:,None]*X)
    res=minimize(lambda z:z[2],[0.,0.,2.],method="SLSQP",jac=lambda z:np.array([0,0,1.]),
        constraints=[dict(type="ineq",fun=lambda z:z[2]-fun(z),jac=lambda z:np.column_stack((-jac(z),np.ones(len(A)))))],
        options={"ftol":1e-12,"maxiter":120})
    z=res.x
    active=np.flatnonzero(fun(z)>=fun(z).max()-1e-7)
    L=np.vstack([jac(z)[active].T,np.ones(len(active))])
    alpha,_=nnls(L,np.array([0.,0.,1.]))
    # Rational feasible dual direction and primal mixture. No confidence in
    # optimizer convergence needed: verify both endpoints in exact arithmetic.
    t,u=F(float(z[0])).limit_denominator(10**8)/25,F(float(z[1])).limit_denominator(10**8)
    hi=max(sum(w*(1+t*x+u*y)**2 for w,(x,y) in zip(row,P)) for row in W)
    a=[round(10**10*v) for v in alpha]
    assert sum(a)>0
    q=[sum(F(k,sum(a))*W[i][s] for i,k in zip(active,a)) for s in range(5)]
    x,y=zip(*P)
    dot=lambda g,h:sum(w*r*s for w,r,s in zip(q,g,h))
    one=[1]*5
    A1,B1,C1,D1,E1=dot(x,x),dot(x,y),dot(y,y),dot(one,x),dot(one,y)
    det=A1*C1-B1**2
    assert det>0
    lo=sum(q)-(C1*D1**2-2*B1*D1*E1+A1*E1**2)/det
    assert 0<lo<=hi and hi-lo<F(1,10**7), (lo,hi)
    return lo,hi

def scan(e):
    U=[-1,11,25,-25]
    L=[1-e,10,9,-11-e,17,18]
    P=[(F(x),F(1)) for x in U]+[(F(x),F(-1)) for x in L]
    count=dict(infeasible=0,immobile=0,both_M_only=0,one_E=0,both_E=0)
    results=[]
    for sub in combinations(range(1,10),4):
        ids=[(0,*sub),tuple(sorted(set(range(1,10))-set(sub)))]
        pair=[[P[i] for i in j] for j in ids]
        V=[vertices(p) for p in pair]
        if not all(V):
            count["infeasible"]+=1
            continue
        st=[status(p,v) for p,v in zip(pair,V)]
        if not all(st):
            count["immobile"]+=1
            continue
        nE=st.count(2)
        count[["both_M_only","one_E","both_E"][nE]]+=1
        if nE==2:
            assert all(((0 in j)==(4 in j)) and ((1 in j)==(7 in j)) and sum(k<4 for k in j)==2 for j in ids)
        bounds=[certificate(p,v) for p,v in zip(pair,V)]
        lo=min(x[0] for x in bounds)
        hi=min(x[1] for x in bounds)
        results.append(dict(layout=ids,status=st,lo=lo,hi=hi))
    def best(rows):
        lo=max(r["lo"] for r in rows)
        hi=max(r["hi"] for r in rows)
        r=max(rows,key=lambda r:r["lo"])
        return dict(layout=r["layout"],b_lower=float(lo),b_upper=float(hi),V_min=[float(2/hi),float(2/lo)]),lo,hi
    A,al,ah=best(results)
    B,bl,bh=best([r for r in results if r["status"]==[2,2]])
    assert al>bh*44 and len(results)==42 and count["both_E"]==12
    for r in results:
        for k in ("lo","hi"):r[k]=str(r[k])
    return dict(epsilon=float(e),counts=count,M=A,E=B,ratio=[float(al/bh),float(ah/bl)],all_identifiable=results)

if __name__=="__main__":
    data=[]
    for e in [F(2),F(1),F(1,10),F(1,100)]:
        r=scan(e)
        print(r["epsilon"],r["counts"],r["M"],r["E"],r["ratio"],flush=True)
        data.append(r)
    Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
