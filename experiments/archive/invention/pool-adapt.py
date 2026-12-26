"""Learn anonymous goal alignments, then run a fresh independent admission test at each look."""
import runpy,json
from pathlib import Path
import numpy as np
c=runpy.run_path(str(Path(__file__).with_name('pool-chain.py')))
from itertools import permutations,product
Z=c['Z']
def remap(table,code):
    return table[np.arange(729)[:,None],code[Z]]
def align(table):
    # Compare columns across late z after completing x6. No reward model or signs.
    T=np.stack([table[Z==i] for i in range(3)])
    centered=T-T.mean(-1,keepdims=True)
    C=np.array([[(0,1,2),x,y] for x,y in product(list(permutations(range(3))),repeat=2)])
    merit=[np.linalg.norm(np.stack([centered[z][:,p[z]] for z in range(3)]).sum(0)) for p in C]
    return C[int(np.argmax(merit))]
def retry(seed):
    R,D=c['world'](seed)
    m,P=c['m'],c['P']
    true=R
    log=0;trace=[]
    for j,(n,N,nv) in enumerate([(24300,24300,4096),(72900,97200,8192)]):
        log=log+P['logging'](seed+100+j*500,true.mean(1),n)
        empirical=P['read'](log,N)
        code=align(empirical)
        h=m['solve'](m['scores'](remap(empirical,code)))
        # d sampled uniformly in the aligned alphabet. The environment evaluates
        # its corresponding raw request code[z,d]. These are identical in law.
        R=true[np.arange(729)[:,None,None],np.arange(9)[None,:,None],code[Z,None,:]]
        read,pi,bound,uniform=c['operator'](h)
        delta=c['validate'](seed+200+j*500,R,read,pi,nv)
        lower=delta-float(np.sqrt(39*bound/nv))
        record=dict(total_fit=N,validation=nv,read_support=len(np.where(pi>0)[0]),
            var=bound,uniform=uniform,delta=delta,lower=lower,exact=bool((code[Z,c['target'](h)]==D).all()),decode=code.tolist())
        trace.append(record)
        if lower>0:break
    result=dict(seed=seed,looks=trace,h=h.tolist(),activated=lower>0)
    if lower>0:
        first,rate=c['serve'](seed+300,h,R,24300)
        mask=c['assignment'](rate)
        table=R[np.arange(729),:,c['target'](h)].reshape(9,81,9).mean(1).T
        final,_=c['serve'](seed+400,h,R,8100,mask)
        result.update(obs_first=first,obs_final=final,first=float(table.mean()),
            final=float((table*mask).sum()/27),mask=mask.tolist(),exact=record['exact'])
    return result
if __name__=='__main__':
    rows=[retry(i) for i in list(range(8880,8896))+list(range(19400,19432))];ok=[r for r in rows if r['activated']]
    stats=dict(seeds=len(rows),passed=len(ok),initial=sum(len(r['looks'])==1 for r in ok),
               exact=sum(r['exact'] for r in ok),total_fit=sum(r['looks'][-1]['total_fit'] for r in rows),
               total_val=sum(x['validation'] for r in rows for x in r['looks']),
               observed1=sum(r['obs_first'] for r in ok),observed2=sum(r['obs_final'] for r in ok),
               n1=24300*len(ok),n2=8100*len(ok))
    if ok:
        for l in ['first','final']:stats[l]=np.mean([r[l] for r in ok])
    for key,subset in [('development',rows[:16]),('new',rows[16:])]:
        stats[key]=dict(total=len(subset),first=sum(x['activated'] and len(x['looks'])==1 for x in subset),
            passed=sum(x['activated'] for x in subset),exact=sum(x.get('exact',False) for x in subset),
            nfit=sum(x['looks'][-1]['total_fit'] for x in subset),nval=sum(y['validation'] for x in subset for y in x['looks']),
            nfirst=sum(x.get('obs_first',0) for x in subset),nfinal=sum(x.get('obs_final',0) for x in subset),
            value=np.mean([x['final'] if x['activated'] else .26+.46/3 for x in subset]))
    print(stats)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=stats,results=rows),indent=2),
        encoding='utf8')
