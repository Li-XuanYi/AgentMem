"""Exhaustively compile terminal programs after discovering an interaction.
Small model: m=3, no script template and no assumed grouping of masks.
"""
from collections import deque,Counter
from pathlib import Path
import runpy,json
api=runpy.run_path(str(Path(__file__).with_name('upgrade-active.py')))
evaluate=api['run']

def programs(B,V,m):
    # Parallel simulation of ALL still possible earlier transport rules.
    allbits=(1<<(1<<m))-1
    masks=[sum(((s>>a)&1)<<s for s in range(1<<m)) for a in range(m)]
    start=(0,0)
    Q=deque([start]);seen={start:()};ans={}
    while Q:
        X,Y=Q.popleft();path=seen[(X,Y)]
        ans.setdefault(Y,path)
        for a in list(range(m))+[-1]:
            if a<0:dest=(0,Y)
            else:
                dest=( (X&masks[a])^(allbits if B>>a&1 else 0), Y^(X if V>>a&1 else 0) )
            if dest not in seen:seen[dest]=path+(a,);Q.append(dest)
    return ans,len(seen)

def one(B,V):
    reply=lambda w:evaluate(w,true,B,V)
    true=5;m=3
    # Learn the two ports from structural credit errors.
    assert reply(())==0 and not any(reply((i,)) for i in range(m))
    J=[[reply((i,j)) for j in range(m)] for i in range(m)]
    if not any(map(any,J)):return None
    i,j=next((i,j) for i in range(m) for j in range(m) if J[i][j])
    b=sum(J[h][j]<<h for h in range(m));v=sum(J[i][h]<<h for h in range(m))
    assert b==B and v==V
    candidates,count=programs(b,v,m)
    assert len(candidates)==256
    scored=[]
    for f,w in candidates.items():
        costs=[]
        for z in (0,1):
            C=[s for s in range(8) if (f>>s)&1==z]
            costs.append((len(C),len(api['grow'](C,m,1))))
        for s in range(8):assert evaluate(w,s,b,v)==(f>>s)&1
        scored.append(dict(word=w,value=f,steps=len(w),n=max(c[0] for c in costs),storage=max(c[1] for c in costs)))
    cheap=min(scored,key=lambda z:(z['n'],z['steps'],z['value']))
    full=min(scored,key=lambda z:(z['storage'],z['n'],z['steps'],z['value']))
    assert full['storage']==7 and full['n']==4 and cheap['n']==4 and cheap['storage']==8
    return dict(b=b,v=v,automaton_states=count,cheap=cheap,full=full)
if __name__=='__main__':
    rows=[r for b in range(8) for v in range(8) if (r:=one(b,v))]
    print(len(rows),[dict(Counter(x[k]['steps'] for x in rows)) for k in ['cheap','full']])
    print(rows[0])
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')
