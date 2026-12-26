"""Late availability subsets: exact expected action utility for all cardinalities.
Only reads completed classifications; no extra calibration or task trials.
"""
import json,math
from collections import Counter
from pathlib import Path
D=json.loads(Path(__file__).with_name('transport-paired.json').read_text(encoding='utf8'))
def C(n,k):
    return math.comb(n,k) if n>=k>=0 else 0
def utility(f,T):
    s=Counter(i for x in T for i in range(15) if x>>i&1)
    rows=[[i for i in range(15) if s[i]==z] for z in sorted({s[i] for i in range(15)},reverse=True)]
    y=[0.]*15;a=15
    for J in rows:
        b=a-len(J)
        r=sum((f>>i)&1 for i in J)/len(J)
        for k in range(1,16):
            y[k-1]+=r*(C(a,k)-C(b,k))/C(15,k)
        a=b
    return y
def run():
    results={}
    for kind in ['pilot','one','fixed','mixed','oracle']:
        v=[]
        for f,e in zip(D['distributions']['1x4']['tables'],D['logs']):
            v.append(utility(f,e['ties'][kind] if kind!='oracle' else [f]))
        a=[sum(col)/len(col) for col in zip(*v)]
        if kind!='oracle':assert abs(a[-1]-D['finite']['all'][kind]['choice_hit'])<1.e-10
        results[kind]=dict(mean=a,by_fold=[[sum(col)/194 for col in zip(*v[j:j+194])] for j in range(0,len(v),194)])
    print(list(zip(*[[round(x*100,4) for x in results[k]['mean']] for k in results])))
    return results
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(run(),indent=2),encoding='utf8')
