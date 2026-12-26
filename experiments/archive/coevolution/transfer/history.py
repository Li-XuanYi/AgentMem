"""Independent validation via history-dependent behavioral strategies.
No moment restrictions or sign sampling law supplied to the solver.
"""
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def check(previous,branches=None):
    # Each previous port is a list of input IDs. One final port per competing
    # read function shares the same previous behavior on every prior history.
    col={}; equations=[]; rhs=[]
    def var(key):
        if key not in col: col[key]=len(col)
        return col[key]
    def add(row,value):
        equations.append(row);rhs.append(value)
    def entry(t,tag,h,a):
        return var((t,tag,h,a))
    m=var('lower_bound')
    d=len(previous)
    for j in range(d+1+int(branches is not None)):
        for tag,S in enumerate((branches if j>d else ([previous[j-1]] if j else [[]]))):
            history=list(product([-1,1],repeat=2*j))
            for h in history:
                row={entry(j,tag,h,a):1 for a in (-1,1)}
                if j:
                    row[entry(j-1,0,h[:-2],h[-2])]=-1
                add(row,int(j==0))
            # 0: absent, 1: a pure baseline, 2: a pure effect.
            for mon in product(range(3),repeat=j):
                target=(j>0 and all(z==2*int(i in S) for i,z in enumerate(mon)))
                row={}
                for h in history:
                    weight=1
                    for i,z in enumerate(mon):
                        if z:weight*=h[2*i+1]
                        if z==2:weight*=h[2*i]
                    for a in (-1,1):row[entry(j,tag,h,a)]=a*weight
                fixed=target and branches is not None and j<=d
                if target and not fixed: row[m]=-(2**j)
                add(row,(2**j)/2 if fixed else 0)
    entries=[(i,j,v) for i,row in enumerate(equations) for j,v in row.items()]
    i,j,v=zip(*entries)
    M=coo_matrix((v,(i,j)),shape=(len(rhs),len(col))).tocsr()
    obj=np.zeros(len(col));obj[m]=-1
    sol=linprog(obj,A_eq=M,b_eq=rhs,method='highs')
    assert sol.success
    return dict(value=-sol.fun,variables=len(col),equations=len(rhs),max_error=max(abs(M@sol.x-rhs)))

if __name__=='__main__':
    base=[[0],[0],[2]]
    alternatives=[[i for i in range(4) if s>>i&1] for s in range(1,16)]
    results=dict(higher_order=check([[0],[1],[1],[1,2,3]]),
                 one_extension=check(base,[[1,3]]),all_extensions=check(base,alternatives))
    for row,val in zip(results.values(),[.4,.5,1/3]):
        assert abs(row["value"]-val)<1e-7
    report=json.dumps(results,indent=2)+'\n'
    print(report);Path(__file__).with_suffix('.json').write_text(report,encoding='utf-8')