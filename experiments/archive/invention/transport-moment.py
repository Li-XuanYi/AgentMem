"""Learn the available memory machines from an anonymous tool interface.
No physical labels or relations supplied to the machine synthesis functions.
"""
import numpy as np
from collections import Counter,deque
from fractions import Fraction as F
import itertools as it,random,runpy,math,json
from pathlib import Path
env=runpy.run_path(str(Path(__file__).with_name('transport-discover.py')))

def comp(t,u):return tuple(t[i] for i in u)
def identity(n):return tuple(range(n))
def traverse(T):
    root=identity(len(T[0]));G=[root];seen={root:0};edge=[]
    for p in G:
        row=[]
        for a in T:
            x=comp(a,p)
            if x not in seen:seen[x]=len(G);G.append(x)
            row.append(seen[x])
        edge.append(row)
    return G,edge

def order(p):
    x=p;k=1
    while x!=identity(len(x)):k+=1;x=comp(p,x)
    return k
def cyc(p):
    A=set(p);out=[]
    while A:
        i=A.pop();x=p[i];k=1
        while x!=i:A.remove(x);x=p[x];k+=1
        out.append(k)
    return tuple(sorted(out))

def machines(T,M):
    # Enumerate images of the two generator buttons up to simultaneous
    # renaming. A transitive image is accepted iff the tool relations hold.
    G,edge=traverse(T);out={};orders=list(map(order,T))
    assert len(T)==2
    for d in range(1,M+1):
        options=[[p for p in it.permutations(range(d)) if o%order(p)==0] for o in orders]
        j=max(range(2),key=lambda i:len(options[i]))
        options[j]=list({cyc(p):p for p in options[j]}.values())
        for A in it.product(*options):
            z=[identity(d)];ok=True
            for j,row in enumerate(edge):
                for a,r in enumerate(row):
                    w=comp(A[a],z[j])
                    if r==len(z):z.append(w)
                    elif z[r]!=w:ok=False;break
                if not ok:break
            if not ok or len(set(x[0] for x in z))!=d:continue
            Hs=[tuple(i for i,p in enumerate(z) if p[s]==s) for s in range(d)]
            sig=tuple(sorted(set(Hs)))
            out.setdefault(sig,dict(A=A,H=Hs,z=z))
    return G,list(out.values())

def mask_action(p):
    a=np.array([0],dtype=np.int32)
    for j in p:a=np.r_[a,a+(1<<j)]
    return a

def generators(G,H):
    got=[0];seen={0};idx={g:i for i,g in enumerate(G)};gen=[]
    for i in H:
        if i in seen:continue
        gen.append(i)
        for j in got:
            for k in gen:
                r=idx[comp(G[k],G[j])]
                if r not in seen:seen.add(r);got.append(r)
        if len(seen)==len(H):break
    assert seen==set(H)
    return gen

def unique(a):return np.unique(a,axis=0,return_inverse=True)[1].reshape(-1)
def catalog(G,Q,n):
    # For one representative of each conjugacy class, enumerate masks
    # modulo its stabilizer. Conjugate roots follow by relabeling.
    H=Q['H'][0];gen=generators(G,H)
    acts=[mask_action(G[k]) for k in gen]
    N=1<<n;lab=np.full(N,-1,dtype=np.int32);orb=[]
    for i in range(N):
        if lab[i]>=0:continue
        j=len(orb);w=[i];lab[i]=j
        for b in w:
            for p in acts:
                z=int(p[b])
                if lab[z]<0:lab[z]=j;w.append(z)
        orb.append(w)
    reps=[s[0] for s in orb];lens=np.array([x.bit_count() for x in reps])
    # Count each probe orbit's coefficient in each possible response orbit.
    C=np.zeros((len(reps),len(reps)),dtype=np.int32)
    for i,f in enumerate(reps):
        j=f
        while j:
            C[i,lab[j]]+=1;j=(j-1)&f
    root_maps=[]
    for s in range(len(Q['A'][0])):
        k=next(k for k,t in enumerate(Q['z']) if t[s]==0)
        root_maps.append(lab[mask_action(G[k])])
    maps=np.stack(root_maps,axis=1)
    codes=[];last=None
    for r in range(1,n+1):
        z=unique(C[:,lens<=r])
        code=unique(z[maps]);codes.append(code)
        if len(set(z))==len(reps):
            codes.extend([code]*(n-r));break
    return dict(codes=codes,orb=orb,C=C,maps=maps,lens=lens,A=Q['A'],gen=gen)

def counts(sig):
    c=np.bincount(sig)
    return dict(classes=len(c),unique=int((c==1).sum()),largest=int(max(c)))
def together(X):
    return unique(np.stack(X,axis=1))

def search_result(arr):
    old=next(t for t in arr if counts(t['codes'][0])['classes']>16)
    rest=[t for t in arr if t is not old]
    new=next(t for t in rest if len(t['A'][0])==6)
    static=together([t['codes'][-1] for t in arr if t is not new])
    born=new['codes'][1]
    print('minus new',counts(static))
    ans=[];F=range(len(static));cache={}
    for f in sorted(F,key=lambda k:k.bit_count()):
        k=static[f]
        if k not in cache:cache[k]=f
        else:
            g=cache[k]
            if born[f]!=born[g]:ans.append((g,f));break
    print('unrecoverable examples',ans)
    # If every shared blind pair is also blind to this operator,
    # display the benefit at equal probe depth instead.
    for r in range(2,9):
        bound=together([t['codes'][r-1] if t is not new else t['codes'][r-2] for t in arr])
        born=new['codes'][r-1];cache={}
        for f in sorted(F,key=lambda k:k.bit_count()):
            k=bound[f]
            if k not in cache:cache[k]=f
            elif born[cache[k]]!=born[f]:
                g=cache[k]
                if not ans:ans.append((g,f))
                break
        if ans:break
    print('examples',ans)
    if not ans:return None
    g,f=ans[0];A=new
    probes=[]
    for s,(i,j) in enumerate(zip(A['maps'][g],A['maps'][f])):
        for t in np.flatnonzero(A['C'][i]!=A['C'][j]):
            b=A['orb'][t];x=A['C'][i,t];y=A['C'][j,t]
            probes.append((b[0].bit_count(),-abs(int(x-y))/len(b),s,int(t),int(x),int(y),len(b)))
    r,neg,s,t,x,y,l=min(probes)
    return dict(pair=[g,f],arity=r,root=s,p1=x,p2=y,denominator=l,stencil=A['orb'][t],
        operator=A['A'],invisible_forever_without=bool(static[f]==static[g]))
def main():
    tool,keys=env['make_tool'](random.Random(61131))
    words,T,calls=env['language'](lambda w:tool(0,w),range(2))
    G,Q=machines(T,6);n=len(words)
    print(len(G),[q['A'] for q in Q],flush=True)
    Z=[catalog(G,q,n) for q in Q]
    allrows=[]
    for i,t in enumerate(Z):
        c=[counts(x) for x in t['codes']]
        print(i,c[:6],flush=True)
        allrows.append(dict(transition=t['A'],stabilizer_generators=t['gen'],levels=c))
    combined=[counts(together([t['codes'][i] for t in Z])) for i in range(n)]
    print(combined)
    w=search_result(Z);print(w)
    return dict(calibration=calls,programs=words,acts=T,group=len(G),machines=allrows,complete=combined,witness=w)
if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(main(),indent=1)+'\n',encoding='utf8')
