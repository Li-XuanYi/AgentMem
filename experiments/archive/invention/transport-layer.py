"""Find the first separating experiment, verify response counts directly."""
from pathlib import Path
import random,runpy,json
from collections import Counter
import numpy as np
m=runpy.run_path(str(Path(__file__).with_name('transport-moment.py')))
def run():
    e=m['env'];oracle,_=e['make_tool'](random.Random(61131))
    W,T,_=e['language'](lambda w:oracle(0,w),range(2));G,Q=m['machines'](T,6)
    tables=[m['catalog'](G,q,len(W)) for q in Q]
    rows=[]
    for sole in range(2,5):
        prev=m['together']([t['codes'][sole-2] for t in tables])
        cur=m['together']([t['codes'][sole-1] for t in tables])
        possible=[]
        for mask in range(len(cur)):
            if cur[mask]!=cur[0]:possible.append(mask)
        memo={};examples=[]
        for f in sorted(possible,key=lambda x:(x.bit_count(),x)):
            key=prev[f]
            if key not in memo:memo[key]=f
            elif cur[f]!=cur[memo[key]]:examples.append((memo[key],f))
        # Use the first example in increasing response support.
        w0,w1=examples[0];opts=[]
        for j,t in enumerate(tables):
            for s,(i,k) in enumerate(zip(t['maps'][w0],t['maps'][w1])):
                for orbit in np.flatnonzero(t['C'][i]!=t['C'][k]):
                    b=t['orb'][orbit];gap=int(abs(t['C'][i,orbit]-t['C'][k,orbit]))
                    opts.append((b[0].bit_count(),-gap/len(b),len(t['A'][0]),j,s,int(orbit)))
        r,_,size,j,s,b=min(opts);assert r==sole
        A=tables[j];R=Q[j];bucket=A['orb'][b]
        tests=[]
        for z in range(size):
            h=next(G[i] for i,u in enumerate(R['z']) if u[0]==z)
            tests.append([e['move'](h,u) for u in bucket])
        roots=[(g,rr[s]) for g,rr in zip(G,R['z'])]
        exact=[]
        for f in (w0,w1):
            hits={sum((u & msk)==u for u in tests[z]) for g,z in roots for msk in [e['move'](g,f)]}
            assert len(hits)==1
            exact.append(int(hits.pop()))
        assert exact[0]!=exact[1]
        rows.append(dict(worlds=[w0,w1],arity=r,states=size,root=s,operator=j,probe=bucket[0],
                         response_counts=exact,denominator=len(bucket),verified_pairs=2*len(G)*len(bucket)))
    return rows
if __name__=='__main__':
    z=run();print(z);Path(__file__).with_suffix('.json').write_text(json.dumps(z,indent=2),encoding='utf8')
