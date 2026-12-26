"""Continuous finite-action service with a fixed 1,280-state budget.
Synthetic acceptance rules; one irrevocable combined action and one bit per job.
The agent has no epoch-boundary notification, rule ID, old copies or replays.
"""
from pathlib import Path
from itertools import product
import random,math,runpy,json
lib=runpy.run_path(str(Path(__file__).with_name('pool-grow.py')))
Frame=lib['Frame'];dot=lib['dot'];act=lib['act'];draw=lib['draw'];scale=lib['scale']
N=8;P=5;M=P*2**N;L=256
base=(1,)*N
def diff(a,b):return tuple((x-y)%P for x,y in zip(a,b))
def normal(v):return scale(pow(next(x for x in v if x),-1,P),v,P)
def table(f):
    return dict(row=f[0],decode=f[1])
def encode(controls,goals):
    return tuple(a[1][d] for a,d in zip(controls,goals))

def physical(B,goal_fn,execution_rng,tape,q,read):
    # Early attempts are committed on the unmodified tool BEFORE any
    # transformations. No commands depend on goals before goal_fn().
    piv=B.J
    early=B.free[:q];live=[i for i in range(N) if i not in early]
    tracked=B.free[q:] if read else []
    stay=[i for i in live if i not in tracked]
    x=[None]*N;public={i:tape.randrange(P) for i in early+tracked}
    for i in early:x[i]=public[i]
    ref=public.copy()
    if read:
        # Tracked positions are private. Their original values are redrawn
        # from the public tape at settlement.
        loc={i:public[i] for i in tracked}
        count=P**len(tracked)*(2*P)**len(stay)
    else:
        loc={};count=(2**len(stay))*P**B.r
    s={i:1 for i in stay};z=[0]*B.r
    assert count<=M or q==0
    # Ground truth used only for evaluating the one joint physical action.
    sign=[1]*N;offset=[0]*N
    for _ in range(L):
        i=execution_rng.randrange(N);a=execution_rng.choice([-1,1]);v=execution_rng.randrange(P)
        sign[i]*=a;offset[i]=(a*offset[i]+v)%P
        if i in s:
            s[i]*=a
            for k,row in enumerate(B.A):z[k]=(z[k]+row[i]*s[i]*v)%P
        elif i in loc:loc[i]=(a*loc[i]+v)%P
    goals=goal_fn()
    goal=diff(goals,act(B.A,tuple(ref.get(i,0) for i in range(N)),P))
    # Untracked partial freedom at the end is resolved uniformly.
    F=Frame([tuple(w[i] for i in stay) for w in B.A],len(stay),P)
    virtual=F.choose(lib['plus'](goal,z,P),draw(tape,len(F.free),P))
    y={i:s[i]*virtual[k]%P for k,i in enumerate(stay)}
    y.update(loc)
    # The learning code receives a receipt only if all addresses are
    # reconstructible. Its receipt is computed without sign[] or offset[].
    receipt=B.choose(goals,tuple(ref[i] for i in B.free)) if read else None
    for i in live:x[i]=(sign[i]*(y[i]-offset[i]))%P
    assert act(B.A,x,P)==goals and (not read or tuple(x)==receipt)
    return tuple(x),receipt,count

def identify(batch):
    # Positive examples with the SAME external target define neutral edits.
    seen={};D=[]
    for x,d,y in batch:
        if y:
            if d in seen:D.append(diff(x,seen[d]))
            else:seen[d]=x
    if len(seen)<P or len(D)<N-1:return None
    # Only the independent differences are needed.
    basis=[]
    for v in D:
        if not Frame(basis,N,P).inside(v):basis.append(v)
        if len(basis)==N-1:break
    if len(basis)!=N-1:return None
    kernel=normal(Frame(basis,N,P).tangent()[0])
    decoder=tuple(dot(kernel,seen[i],P) for i in range(P))
    if len(set(decoder))!=P:return None
    if any(int(dot(kernel,x,P)==decoder[d])!=y for x,d,y in batch):return None
    return kernel,decoder

def one(seed,mode):
    r=random.Random(seed);tape=random.Random(291713+seed);stream=random.Random(74280+seed)
    library=[]
    for j in range(4):
        while True:
            v=draw(r,N,P)
            if not Frame([base]+[a[0] for a in library],N,P).inside(v):break
        perm=list(range(P));r.shuffle(perm);library.append((normal(v),tuple(perm)))
    sequence=(0,1,2,1,3,0)
    # A shape-independent schedule generated before the experiment. At
    # boundary changes the agent sees only the next normal execution.
    lengths=[r.randrange(210,271) for _ in sequence]
    trials=[(j,i) for j,count in zip(sequence,lengths) for i in range(count)]
    log=[];events=[];active=None;cache=[];confirm=None;samples=[];pending=0;archive=0
    chosen=None;hits=0;delay=[];recognised=0
    C=([base],(base,tuple(range(P))))
    service=Frame([base],N,P)
    for step,(j,i) in enumerate(trials):
        # Hidden request mapping and environment state never enter a learner
        # function. A changing regime is not part of its inputs.
        if i==0:delay.append(None)
        role=active if active else confirm
        if mode=='full':role=library[j]
        R=Frame([base,role[0]],N,P) if role else service
        read=mode!='blind' and mode!='full' and not role
        # The conventional monitor keeps delivering old quotas during drift.
        if mode=='full':q=0
        elif mode=='early':q=len(R.free) if read else 3
        elif read:
            q=next(q for q in range(len(R.free)+1) if 2**R.r*P**(N-q)<=M)
        elif role:q=3
        else:q=0
        external=[]
        def request():
            s=r.randrange(P);d=r.randrange(P)
            external.extend([s,d])
            return (s,role[1][d]) if role else (s,)
        x,receipt,count=physical(R,request,stream,tape,q,read)
        old,d=external
        assert dot(x,base,P)==old
        y=int(dot(library[j][0],x,P)==library[j][1][d])
        hits+=y
        if role==library[j] and active and delay[-1] is None:delay[-1]=i
        log.append((step,j,y,q,count,read))
        if mode in ('blind','full'):continue
        if active:
            if not y:
                events.append((step,'refuted'));active=None;samples=[];chosen=None
            continue
        if confirm:
            if not y:
                events.append((step,'rejected'));samples=[];confirm=None;pending=0;chosen=None
            else:
                pending-=1
                if pending==0:
                    active=confirm;confirm=None
                    if active not in cache:cache.append(active)
                    else:recognised+=1
                    events.append((step,'installed',table(active)))
            continue
        assert receipt is not None
        samples.append((receipt,d,y))
        matches=[c for c in cache if all(int(dot(c[0],a,P)==c[1][h])==g for a,h,g in samples)]
        if len(samples)>=14 and len(matches)==1:
            confirm=matches[0];pending=8;events.append((step,'reused'));continue
        if y:
            confirm=identify(samples)
            if confirm:pending=8;events.append((step,'new'))
        if len(samples)>175:samples=samples[-160:]
        archive=max(archive,len(samples))
    return dict(seed=seed,algorithm=mode,decisions=len(log),success=hits,peak=max(u[4] for u in log),
         early_actions=sum(u[3] for u in log),discovery_jobs=sum(u[5] for u in log),
         max_archive_rows=archive,reuses=recognised,learned=len(cache),events=events,
         lengths=lengths,recovery=delay,base_guaranteed=len(log),sufficiency_check=True)
if __name__=='__main__':
    sims=[one(72213+i,m) for i in range(8) for m in ('blind','timing','early','full')]
    def summarize(X):
        l=[r for x in X for r in x['recovery'] if r is not None]
        return dict(success=sum(r['success'] for r in X),trials=sum(r['decisions'] for r in X),
                peak=max(r['peak'] for r in X),largest_archive=max(r['max_archive_rows'] for r in X),
                precommitted=sum(r['early_actions'] for r in X),passes=len(l),discovery=sum(r['discovery_jobs'] for r in X),
                reuses=sum(r['reuses'] for r in X),learned=sum(r['learned'] for r in X),
                mean_delay=sum(l)/len(l) if l else None)
    stats={m:summarize([x for x in sims if x['algorithm']==m]) for m in ('blind','timing','early','full')}
    print(stats)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=stats,runs=sims),indent=2),encoding='utf8')
