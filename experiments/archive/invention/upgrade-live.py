"""Bit-parallel implementation: one bit position = one still auditable program.
Only the verifier can read the original sequence, and it supplies its own answers.
"""
from pathlib import Path
import runpy,time,random,json,math
api=runpy.run_path(str(Path(__file__).with_name('upgrade-active.py')))
ids,_=api['ball_map']()
grow=api['grow'];run=api['run'];block=api['block']

class Live:
    def __init__(self,m,C):
        self.m=m
        self.C=sorted(C)
        self.R=len(C)
        self.mask=(1<<self.R)-1
        self.S=[sum(1<<i for i,s in enumerate(self.C) if (s>>j)&1) for j in range(m)]
        self.X=[0]*m
        self.M=[[0]*m for i in range(m)]
    def ingest(self,stream):
        m=self.m;X=self.X;M=self.M;S=self.S;ones=self.mask
        for e in stream:
            if e<0:
                X[:]=[0]*m
            else:
                v=M[e];bit=S[e]
                for i in range(m):
                    v[i]^=X[i]
                    X[i]&=bit
                X[e]^=ones
    def dump(self):
        # All mapping and code metadata are shared for every pending job.
        w=sum(x<<((i*self.m+j)*self.R) for i,row in enumerate(self.M) for j,x in enumerate(row))
        return w.to_bytes((self.R*self.m*self.m+7)//8,'little')

def query(blob,C,s,b,v,m):
    z=int.from_bytes(blob,'little');R=len(C);i=C.index(s)
    y=0
    for c in range(m):
        if not (v>>c)&1:continue
        for a in range(m):
            if (b>>a)&1:y^=(z>>(R*(m*c+a)+i))&1
    return y

def simulate(m,L):
    rnd=random.Random(9200+m)
    s=rnd.randrange(2**m);b0=rnd.randrange(1,2**m);v0=rnd.randrange(1,2**m)
    pilot=lambda w:run(w,s,b0,v0)
    # Old, one-bit candidate refuted by zero responses to all one-step words
    # and a positive two-step result. Mixed differences identify the ports.
    assert not pilot(()) and not any(pilot((e,)) for e in range(m))
    b=[pilot((i,j)) for i in range(m) for j in range(m)]
    i,j=divmod(b.index(1),m)
    B=sum((b[l*m+j]<<l) for l in range(m))
    V=sum((b[i*m+l]<<l) for l in range(m))
    assert B==b0 and V==v0
    # Same number of early bit outcomes; no controller can see s.
    groups=[];straight=[];psteps=0;asteps=0
    for a in range(0,m,7):
        g=t=0
        for k in range(4):
            w,_=api['compile_truth']([x>>k&1 for x in ids],7,i,j,range(a,a+7))
            g|=pilot(w)<<k;psteps+=len(w)
            u=block(i,(a+k,),j);t|=pilot(u)<<k;asteps+=len(u)
        groups.append([x for x in range(128) if ids[x]==g])
        straight.append([x for x in range(128) if x%16==t])
    def combine(group):
        return sorted(grow([sum(x<<(7*index) for index,x in enumerate(bits))
                            for bits in api['product'](*group)],m,m//7))
    C=combine(groups);basic=combine(straight)
    controls=[('joint',C,psteps),('single',basic,asteps)]
    if m==7:controls.append(('defer',list(range(2**m)),0))
    # Workload is synthetic. Replay cost is charged separately.
    stream=tuple(rnd.randrange(-1,m) for _ in range(L))
    rows=[];blobs={}
    for name,names,cost in controls:
        acc=Live(m,names);t0=time.perf_counter()
        acc.ingest(iter(stream));blob=acc.dump()
        secs=time.perf_counter()-t0
        del acc
        blobs[name]=blob
        size=len(blob)
        rows.append(dict(protocol=name,eligible=len(names),words_to_probe=cost,
              sealed_bytes=size,raw_packed=math.ceil(L*math.log2(m+1)/8),seconds=secs,
              ideal_break_even=math.ceil(m*m*len(names)/math.log2(m+1)),
              scratch_bits=m*len(names),shared_scalar_bits=m*len(names)))
    # The stream ends and is no longer accessible to the agent.
    # The independent verifier alone receives its contents.
    def verifier(candidate,B,V):
        return run(stream,candidate,B,V)
    # Release the remaining maintenance queries after job expiration.
    found=sum(pilot(block(i,(a,),j))<<a for a in range(m))
    assert found==s
    candidates=sorted(grow([found],m//1,m//7))
    checks=0;nonzero=0
    # Test every candidate for seven roles. For fourteen roles, sample 16
    # candidates per port pair from the radius-two neighborhood.
    for trial in range(2):
        B=rnd.randrange(1,2**m);V=rnd.randrange(1,2**m)
        ref=verifier(found,B,V)
        for c in (candidates if m==7 else rnd.sample(candidates,16)):
            truth=verifier(c,B,V)
            for name,names,_ in controls:
                answer=query(blobs[name],names,c,B,V,m)
                assert answer==truth
            nonzero+=ref!=truth;checks+=1
    return dict(m=m,length=L,queries=checks,nonzero=nonzero,comparisons=rows)
if __name__=='__main__':
    z=[simulate(7,262144),simulate(14,262144)]
    print(z)
    Path(__file__).with_suffix('.json').write_text(json.dumps(z,indent=2)+'\n',encoding='utf8')
