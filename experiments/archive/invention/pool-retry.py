"""Two prespecified looks, familywise per-stream false installation bound of 5%."""
import runpy,json
from pathlib import Path
import numpy as np
c=runpy.run_path(str(Path(__file__).with_name('pool-chain.py')))
def retry(seed):
    R,D=c['world'](seed)
    m,P=c['m'],c['P']
    log=0;trace=[]
    for j,(n,N,nv) in enumerate([(24300,24300,4096),(72900,97200,8192)]):
        log=log+P['logging'](seed+100+j*500,R.mean(1),n)
        h=m['solve'](m['scores'](P['read'](log,N)))
        read,pi,bound,uniform=c['operator'](h)
        delta=c['validate'](seed+200+j*500,R,read,pi,nv)
        lower=delta-float(np.sqrt(39*bound/nv))
        record=dict(total_fit=N,validation=nv,read_support=len(np.where(pi>0)[0]),
            var=bound,uniform=uniform,delta=delta,lower=lower,exact=bool((c['target'](h)==D).all()))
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
    rows=[retry(8880+i) for i in range(16)];ok=[r for r in rows if r['activated']]
    stats=dict(seeds=len(rows),passed=len(ok),initial=sum(len(r['looks'])==1 for r in ok),
               exact=sum(r['exact'] for r in ok),total_fit=sum(r['looks'][-1]['total_fit'] for r in rows),
               total_val=sum(x['validation'] for r in rows for x in r['looks']),
               observed1=sum(r['obs_first'] for r in ok),observed2=sum(r['obs_final'] for r in ok),
               n1=24300*len(ok),n2=8100*len(ok))
    if ok:
        for l in ['first','final']:stats[l]=np.mean([r[l] for r in ok])
    print(stats)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(summary=stats,results=rows),indent=2),
        encoding='utf8')
