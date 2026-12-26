"""Synthetic test of learned late memory codes and version-weighted credit.
Run with python -B loop.py. No language model or external environment is used.
"""
from pathlib import Path
import json
import numpy as np

N_ADDR, N_ROLE, N_SWITCH = 8, 6, 8
P_SLOT, P_B, P_PAIR = .05, .025, .0375
B, PAIR, REST = N_ADDR, N_ADDR+1, N_ADDR+2
PROB = np.array([P_SLOT]*N_ADDR + [P_B, P_PAIR, 1-N_ADDR*P_SLOT-P_B-P_PAIR])
ETA = .5
TRIALS, TRAIN, NEXT = 400, 4096, 384
SEED = 2426
# The unrestricted controller can use full amplitude and either direction,
# whereas a descendant preserving direction may only use the common segment.
def common_power():
    # For X=1, p_pair + p_slot K_A + p_B K_B = 0. For X=-1 reflect.
    proj = lambda p,q: (max(-1.,(-P_PAIR-q)/p), min(1.,(-P_PAIR+q)/p))
    a, b = proj(P_SLOT,P_B), proj(P_B,P_SLOT)
    assert a[1] < 0 and b[0] < 0 < b[1]
    return -a[1]

G = common_power()
assert np.isclose(G,.25)

def sample(rng,n,world,focus=None):
    j,l,pos = world
    q = PROB.copy()
    if focus is not None:
        q *= 1-ETA
        q[focus] += ETA
    a = rng.choice(len(q),size=n,p=q)
    # Early observations: independent source signs and workflow types.
    role = rng.integers(N_ROLE,size=n)
    x = rng.choice([-1,1],size=(n,N_ADDR))
    c = rng.choice([-1,1],size=n)
    switches = rng.choice([-1,1],size=(n,N_SWITCH))
    # Future outcome depends on an early binding and a late decision.
    # B contains a stronger distractor correlation without inherited support.
    b = -x[:,j]*c
    mean = (.5+(a==j)*b*(.22*pos[role]+.21*switches[:,l])+
            (a==B)*b*.36)
    y = (rng.random(n)<mean).astype(float)
    delay = rng.integers(1,513,size=n)
    # All inference waits for the full signed batch. Reordering has no effect.
    order = np.argsort(np.arange(n)+delay)
    return tuple(v[order] for v in (a, role, x, c, switches, y, q[a]/PROB[a]))

def fit(batch):
    a,r,x,c,d,y,weight=batch
    # 3 codes {0,-G,+G}. The observed sign is only available before the gap.
    # The same controller is compiled independently for each source.
    ret = (y-.5)*c/weight
    w = np.zeros((N_ADDR,N_ROLE,2))
    for j in range(N_ADDR):
        seen = a==j
        np.add.at(w[j],(r[seen],(x[seen,j]>0).astype(int)),ret[seen]/len(a))
    score = w * np.array([G,-G])
    table = np.where(score>0,np.array([G,-G]),0.)
    selected = int(np.argmax((table*w).sum(axis=(1,2))))
    return selected, table[selected], w

def lookup(batch,k,table):
    a,r,x,c,d,y,weight=batch
    return np.where(a==k,table[r,(x[:,k]>0).astype(int)],0.) * c

def effect(world, k, table):
    j,l,pos=world
    return float((j==k)*P_SLOT*.22*np.mean(pos[:,None]*table*np.array([1,-1])))

def estimate(batch, k, table):
    a,r,x,c,d,y,weight=batch
    f = lookup(batch,k,table)
    return ((y-.5)*f/weight) @ d / len(y)

def truth(world,k,table):
    j,l,pos=world
    # Exact effect of a fresh F*D_l deployment with no choice on B.
    return float((j==k)*P_SLOT*.21*np.mean(table*np.array([1,-1])))

def summarize(v):
    a=np.asarray(v,dtype=float)
    return dict(mean=float(a.mean()),sem=float(a.std(ddof=1)/np.sqrt(len(a))))

def run(seed=SEED):
    info={}
    def add(name,v):
        info.setdefault(name,[]).append(v)
    for i in range(TRIALS):
        rng=np.random.default_rng([seed,i])
        world=(int(rng.integers(N_ADDR)), int(rng.integers(N_SWITCH)),
               rng.permutation(np.array([-1,1]*3)))
        j,l,pos=world
        batch=sample(rng,TRAIN,world)
        k,table,w=fit(batch)
        add('correct_first_address',k==j)
        add('nonzero_cells',np.count_nonzero(table))
        add('first_gain',effect(world,k,table))
        add('first_gate_accuracy',np.mean((table!=0)==(pos[:,None]>0))*(k==j))
        # Same slots, no directional inheritance. Both directions ±1 allowed.
        free=np.sign(w)
        uk=int(np.argmax(np.abs(w).sum(axis=(1,2))))
        add('unconstrained_first_gain',effect(world,uk,free[uk]))
        # Static search having the same feasible endpoint set can recover our code.
        assert np.allclose(np.sum(w[k]*table),np.maximum(w[k]*np.array([G,-G]),0).sum())
        # Single arbitrary legal completion K_A=K_B=−X/2 is not common.
        assert np.isclose(P_PAIR-.5*(P_SLOT+P_B),0)
        add('one_completion_B_unlicensed_mass',P_B)
        add('one_completion_B_observed_gain',P_B*.36*.5)
        # Independent comparisons on exactly the same frozen candidate list.
        target=truth(world,k,table)
        add('true_child_gain_if_switch_known',target)
        for rule,focus in [('uniform',None),('focused',k)]:
            cohort=sample(rng,NEXT,world,focus)
            score=estimate(cohort,k,table)
            picked=int(score.argmax())
            add(rule+'_picked_correct_switch',picked==l)
            add(rule+'_end_to_end_gain',target*(picked==l))
            add(rule+'_mse',(score[l]-target)**2)
            add(rule+'_signed_error',score[l]-target)
            add(rule+'_naive_error',estimate((*cohort[:-1],np.ones(NEXT)),k,table)[l]-target)
        # Equal-capacity, no new state across the gap: ±X collapsed -> b=0.
        # Direct, unconstrained credit with no inheritance is not this baseline.
        add('blank_parent_only_gain',0.)
    for metric in ('picked_correct_switch','end_to_end_gain','mse'):
        info['delta_'+metric]=np.subtract(info['focused_'+metric],info['uniform_'+metric],dtype=float)
    return dict(seed=seed,trials=TRIALS,train=TRAIN,next_batch=NEXT,eta=ETA,
                kappa=G,analytic_mse_second_moment_ratio=P_SLOT/((1-ETA)*P_SLOT+ETA),
                oracle_first_gain=P_SLOT*.22*G*.5,
                oracle_unconstrained_first_gain=P_SLOT*.22,
                results={k:summarize(v) for k,v in info.items()})

if __name__ == '__main__':
    report=run()
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    for name, metric in report["results"].items():
        print(name, '%.8g'%metric["mean"], '+-', '%.3g'%metric["sem"])