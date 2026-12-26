"""Blind discovery from opaque program outcomes. Standard library only.
The oracle is the only code that knows the physical meaning of a plan.
"""
from collections import deque,Counter
from itertools import combinations,permutations
from fractions import Fraction as F
from pathlib import Path
import math,random,json

def make_tool(rng):
    def match(A):
        if not A:yield ();return
        a=A[0]
        for b in A[1:]:
            for z in match([x for x in A if x!=a and x!=b]):
                yield ((a,b),)+z
    singles=list(combinations(range(6),2))
    worlds=[[(x,) for x in singles],list(match(list(range(6))))]
    rng.shuffle(worlds)
    g=list(range(6));rng.shuffle(g)
    t=list(range(6));t[g[0]],t[g[1]]=g[1],g[0]
    u=[g[(g.index(x)+1)%6] for x in range(6)]
    letters=[t,u];rng.shuffle(letters)
    def permute(p,x):return tuple(sorted(tuple(sorted(p[i] for i in z)) for z in x))
    actions=[];tags=[]
    for X in worlds:
        rng.shuffle(X)
        actions.append([tuple(X.index(permute(p,x)) for x in X) for p in letters])
        tags.append(rng.sample(range(100000,1000000),len(X)))
    def run(mode,word):
        i=0
        for a in word:i=actions[mode][a][i]
        return tags[mode][i]
    return run,[len(x[0]) for x in worlds]

def language(endpoint,alphabet):
    # The calibration endpoint is disabled on production prefixes.
    reg={};words=[];todo=deque([()]);trans=[];calls=0
    while todo:
        w=todo.popleft();tag=endpoint(w);calls+=1
        if tag in reg:continue
        reg[tag]=len(words);words.append(w)
        nxt=[]
        for a in alphabet:
            u=w+(a,);todo.append(u);nxt.append(endpoint(u));calls+=1
        trans.append(nxt)
    T=[tuple(reg[v[a]] for v in trans) for a in alphabet]
    assert all(len(set(row))==len(words) for row in T)
    return words,T,calls

def move(P,b):
    j=0
    while b:
        v=b & -b;j|=1<<P[v.bit_length()-1];b-=v
    return j

def discover(T,M):
    # Path-reachability in the action on sets, no relation vocabulary.
    n=len(T[0]);seen=set();ans=[];freq=Counter()
    for init in range(1,(1<<n)-1):
        if init in seen:continue
        Q=[init];seen.add(init)
        for b in Q:
            for p in T:
                c=move(p,b)
                if c not in seen:seen.add(c);Q.append(c)
        freq[len(Q)]+=1
        if len(Q)<=M and 2*init.bit_count()<=n:
            steps=[[Q.index(move(p,b)) for b in Q] for p in T]
            ans.append((Q,steps))
    return ans,dict(sorted(freq.items()))

def joint(T,U):
    start=(tuple(range(len(T[0]))),tuple(range(len(U[0]))))
    Q=[start];seen={start}
    for p,r in Q:
        for t,u in zip(T,U):
            z=tuple(t[x] for x in p),tuple(u[x] for x in r)
            if z not in seen:Q.append(z);seen.add(z)
    return Q

def score(physical,compiled,Fx):
    # Uniform group oracle upper bound. Any fresh decoder may choose ANY
    # output action, and the best is computed after grouping identical states.
    Q,A=compiled;J=joint(physical,A)
    n=len(Fx);best=[];rows=[]
    for u,z in ((u,z) for u in range(len(Q)) for z in range(len(Q))):
        count=0;y=[0]*n
        for p,r in J:
            if r[u]!=z:continue
            count+=1
            for i,j in enumerate(p):y[j]+=Fx[i]
        best.append(F(max(y),count));rows.append(len(set(y)))
    return sum(best,F(0))/len(best),rows

def posterior(T,compiled):
    # The operational meaning of every memory state on this task, derived
    # only from the learned transition tables. No direct object identities.
    Q,A=compiled;J=joint(T,A);n=len(T[0]);result=[]
    for z in range(len(Q)):
        rows=[]
        for i in range(n):
            hist=Counter(p[i] for p,r in J if r[0]==z)
            rows.append(tuple(F(hist[j],sum(hist.values())) for j in range(n)))
        result.append(rows)
    return result

def rank(v):
    d={}
    for raw in v:
        w=list(map(F,raw))
        for j,x in enumerate(w):
            if not x:continue
            if j in d:w=[u-x*q for u,q in zip(w,d[j])]
            else:d[j]=[u/x for u in w];break
    return len(d)

def one(seed,L,R):
    rng=random.Random(seed);oracle,key=make_tool(rng)
    info=[language(lambda w:oracle(i,w),range(2)) for i in (0,1)]
    (w0,T0,c0),(w1,T1,c1)=info
    # Fixed independent calibration probes. The pilot error is only a hit
    # vector. The generator never tells the learner an address or relation.
    targets=[rng.choice(w0),rng.choice(w1)]
    def reward(i,w,goal):return int(oracle(i,w)==oracle(i,goal))
    F0,F1=[[reward(i,w,targets[i]) for w in info[i][0]] for i in (0,1)]
    cand0,freq0=discover(T0,6);cand1,freq1=discover(T1,6)
    assert len(cand0)==1==len(cand1)
    old=max(cand0,key=lambda c:score(T0,c,F0)[0])
    newer=max([old]+cand1,key=lambda c:score(T1,c,F1)[0])
    assert newer!=old
    controls=[[float(score(T,c,y)[0]) for c in [old,newer]] for T,y in [(T0,F0),(T1,F1)]]
    assert controls==[[2/15,1/15],[1/15,2/15]]
    Q,A=newer;n=len(w1)
    # Direct mechanical test: can the old machine transfer the new operator?
    post=posterior(T1,old)
    assert all(x==F(1,n) for row in post for r in row for x in r)
    # All reward functions visible to the signed estimators at the given cap.
    reachable=rank([[int(b>>i&1) for i in range(n)] for b in Q])
    rows=joint(old[1],newer[1])
    assert len(set((p[0],q[0]) for p,q in rows))==36
    # Independent evidence collects terminal results from one physical program
    # per calibration task. The discovery criterion is the signed effect of
    # switching from the selected set to its complement. All new probes
    # carry a sampled group, NEVER an encoded past physical plan.
    groups=[[i for i in range(n) if (b>>i)&1] for b in Q]
    cost=0;trials=0;correct=0;hits=0;oldhits=0;baseline=0;agreement=0
    scores=[0.]*len(Q);counts=[0]*len(Q)
    for j in range(R):
        # Pilot target was part of the previous batch. Service feedback below
        # also holds for a different target, assigned after compression.
        u=rng.randrange(len(Q));z=u
        # A private verifier reproduces the past edit in the same stream.
        stream=tuple(rng.randrange(2) for _ in range(L))
        for a in stream:z=A[a][z]
        cost+=L
        target=targets[1] if j<R//2 else rng.choice(w1)
        tgt=w1.index(target)
        pos=tgt in groups[u]
        # positive service policy vs signed credit. Hold out odd trials
        # from mode discovery. Delay does not alter the group transfer.
        if j%2:
            inside=pos
        else:
            inside=bool(rng.randrange(2))
        choices=[i for i in range(n) if (i in groups[z])==inside]
        x=rng.choice(choices)
        # One production endpoint yields the terminal comparison.
        y=reward(1,w1[x],target+stream)
        # Verifier, outside the production algorithm, uses raw stream.
        past=[r for r in range(n) if (r in groups[u])==inside]
        allowed={oracle(1,w1[r]+stream) for r in past}
        assert len(allowed)==len(past) and oracle(1,w1[x]) in allowed
        assert y==int(oracle(1,w1[x])==oracle(1,target+stream))
        agreement+=1
        if j%2:
            hits+=y;trials+=1
            oldhits+=reward(1,rng.choice(w1),target+stream)
            baseline+=1/n
        elif j<R//2:
            scores[u]+=2*(1 if inside else -1)*y;counts[u]+=1
    effects=[scores[i]/max(counts[i],1) for i in range(len(Q))]
    truth=[1/len(B) if w1.index(targets[1]) in B else -1/(n-len(B)) for B in groups]
    found={i for i,x in enumerate(effects) if x>0}
    selected=set.intersection(*(set(groups[i]) for i in found)) if found else set(range(n))
    # These last intersections are new labels, not a claim that the same
    # six-state implementation can track their identity.
    return dict(seed=seed,secret_modes=key,first_calibration_calls=c0+c1,pilot_calls=len(w0)+len(w1),
                lengths=[max(map(len,W)) for W in (w0,w1)],spectrum=freq1,states=len(Q),
                block_sizes=list(map(len,groups)),memberships=[sum(i in B for B in groups) for i in range(n)],
                joint_state_pairs=36,direction_rank=reachable,service_oracle=controls,
                sequence_events=cost,stream_trials=R,verified=agreement,service_hits=hits,service_n=trials,
                control_hits=oldhits,signs=effects,population=truth,samples=counts,
                recovered_target=selected=={w1.index(targets[1])},
                first_operator=old[1],second_operator=A,blocks=groups,words=w1)
if __name__=='__main__':
    data=[one(61131+i,1024,2400) for i in range(10)]
    out={s:sum(t[s] for t in data) for s in ('verified','sequence_events','service_hits','service_n','control_hits','recovered_target')}
    print(out);print(data[0])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(total=out,runs=data),indent=1)+'\n',encoding='utf8')
