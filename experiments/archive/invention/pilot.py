"""Blind concept + operator synthesis from independently collected terminal feedback.
Training actions, held-out branches, follow-up tasks and evaluation are distinct.
"""
from generator import *
from collections import defaultdict,Counter
from pathlib import Path
import json
W=240
N=16
SEED=741

def summary(v):
    v=np.array(v,dtype=float)
    return [float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]

def signed(rng,mu):
    return np.where(rng.random(np.shape(mu))<(1+mu)*.5,1.,-1.)

def stratified(rng,mu,r):
    return signed(rng,np.repeat(mu[:,None],r,axis=1)).mean(axis=1)

def followup(g,rng):
    # Unknown later task; the same learned distinction can now be useful in
    # the opposite direction. Vary the effect by history, beyond g.
    u=rng.uniform(-1,1,N)
    return .25*rng.choice([-1,1])*g+.72*u

def score(guess,truth):
    i=int(np.argmax(abs(guess)))
    return float(np.sign(guess[i])*truth[i])

def pack(g,i):
    E,V,G=compile_codes(g)
    return dict(id=i,readout=g.tolist(),delta=increments(g).tolist(),
        execution_minus_plus=policies(g).tolist(),write_probability=E.tolist(),
        code_to_read=G.tolist(),code_to_delayed_credit=V.tolist())

def run():
    rng=np.random.default_rng(SEED)
    F,cc,dd,en,peak,ds=pool()
    values=defaultdict(list);sample={};examples=[]
    def record(k,v):values[k].append(float(v))
    for it in range(W):
        # Unknown balanced functions. The learner never receives f1/f2.
        f1=rng.permutation(np.tile([-1,1],8))
        f2=np.empty(N,dtype=int)
        for c in (-1,1):f2[f1==c]=rng.permutation(np.tile([-1,1],4))
        mu1=.68*f1
        mu2=.40*f1+.48*f2
        x1=stratified(rng,mu1,24)
        x2=stratified(rng,mu2,48)
        g1,i=synthesize(x1)
        check_1=stratified(rng,mu1,20)
        admit1=np.mean(g1*check_1)>.15
        b=g1*np.mean(g1*x2)
        g2,j=synthesize(x2-b,g1)
        check_2=stratified(rng,mu2,24)
        admit2=admit1 and np.mean(g2*check_2)>.15
        assert g1@g2==0
        record('g1_exact_and_accepted',admit1 and np.array_equal(f1,g1))
        record('g2_exact_and_accepted',admit2 and np.array_equal(f2,g2))
        record('g2_accepted',admit2)
        record('new_contrast',g2@mu2/N)
        record('oracle_l2_old',np.mean((mu2-g1*(mu2@g1/N))**2))
        record('oracle_l2_after',np.mean((mu2-g1*(mu2@g1/N)-g2*(mu2@g2/N))**2))
        # Which program gets admitted when representation capacity stays at one bit?
        for budget in (2,4,6,8):
            for exact in (True,False):
                z=synthesize(x1,budget=budget,deterministic=exact)
                h,k=z
                name=('det_' if exact else 'rnd_')+str(budget)
                record(name+'_gain',mu1@h/N)
                record(name+'_codes',dd[k] if exact else cc[k])
        for penalty in (0.,.04,.12):
            h,k=synthesize(x1,penalty=penalty)
            record('penalty_'+str(penalty)+'_gain',mu1@h/N)
            record('penalty_'+str(penalty)+'_power',en[k])
        # Oracle future contrast using exact action-to-outcome table, for
        # evaluation only. The selection rule never receives this table.
        mu=followup(g2,rng)
        d=increments(g2);truth=d.T@mu/N
        record('oracle_best_edit',max(abs(truth)))
        book={m:compile_codes(g2,m) for m in ('small','base','bit','exact')}
        for m,(P,V,G) in book.items():
            assert (not m=='small') or len(V)<=8
            record(m+'_levels',len(V))
            record(m+'_noise_power',float(P.mean(axis=0)@(V**2).sum(axis=1)))
            record(m+'_infinite_bias_sq',np.sum(((P@V-d).T@mu/N)**2))
        for n in (64,512,4096):
            paths=rng.integers(N,size=n)
            ys=signed(rng,mu[paths])
            estimates={m:settle(rng,cb,paths,ys) for m,cb in book.items()}
            estimates['swap']=(ds[i][paths]*ys[:,None]).mean(axis=0)*g1[0]
            estimates['last']=np.r_[np.zeros(3),np.mean(ys*g2[paths])]
            estimates['even']=np.repeat(np.mean(ys*g2[paths])/4,4)
            for way,a in estimates.items():
                record(f'{way}_{n}_edit',score(a,truth))
                record(f'{way}_{n}_sqerr',np.sum((a-truth)**2))
        if not sample and dd[j]>8 and np.array_equal(g2,f2):
            sample=dict(world=it,first=pack(g1,i),second=pack(g2,j),
                task_after_eviction=mu.tolist(),true_local_half_differences=truth.tolist(),
                deterministic_codes=int(dd[j]),randomized_codes=int(cc[j]))
    # A two-pattern example checks both new conditional routing and a clash.
    stats={k:summary(v) for k,v in values.items()}
    head=dict(seed=SEED,worlds=W,canonical_programs=len(F),
        random_cost_histogram={int(a):int(b) for a,b in Counter(cc).items()},
        deterministic_cost_histogram={int(a):int(b) for a,b in Counter(dd).items()},
        estimated=[ 'mean','sem_across_worlds'])
    return dict(header=head,results=stats,example=sample)

if __name__=='__main__':
    out=run()
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(out['header'])
    for k,(m,se) in out['results'].items(): print(k,round(m,6),round(se,6))
    print(out['example']['world'])
