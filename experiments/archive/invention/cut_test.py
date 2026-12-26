"""State-only cut, delayed continuation, equivalent controller, and reacquisition.
Run with Python 3.12 and NumPy. Writes only cut_test.json and cut_test.md.
"""
from pathlib import Path
from dataclasses import dataclass
import runpy
import json
import numpy as np

BASE = Path(__file__).resolve().parent
v = runpy.run_path(str(BASE / 'invention.py'), run_name='cut_dependency')
M, K = v['M'], v['K']
W, DELAY = 160, 16384
NA, NB, NV, NT = v['NA'], v['NB'], v['NV'], v['NT']

@dataclass(slots=True)
class Receipt:
    c: np.ndarray
    b: np.ndarray

def delay(receipt):
    """Overwrite a bounded event ring; no earlier observation is retained here."""
    ring = np.empty(64, dtype=np.int64)
    for start in range(0, DELAY, 64):
        ring[:] = np.arange(start, start + 64)
    assert tuple(Receipt.__slots__) == ('c', 'b')
    return receipt

def cut(first, data):
    z, s, y = data[:3]
    c, b = v['prefix_program'](first, z, s)
    j = first[0][1]
    receipt = Receipt(c.copy(), b.copy())
    future_z, future_s, outcome = z[:,j+1:].copy(), s[:,j+1:].copy(), y.copy()
    # Erase observations before the intervening events, not merely after fitting.
    z[:,:j+1] = -1
    s[:,:j+1] = 0
    del z, s, y, data, c, b
    delay(receipt)
    # Only future observations, outcome, and the two-state receipt cross the API.
    return receipt, future_z, future_s, outcome, j+1

def fit(batch, nclasses):
    r, z, s, y, start = batch
    mid = len(y)//2
    choices = []
    for q in range(z.shape[1]):
        idx = r.c*M + z[:, q]
        target = r.b*s[:, q]*y
        h = v['fit_symbol'](idx[:mid], target[:mid], nclasses*M)
        value = v['score'](target[mid:], h[idx[mid:]])
        choices.append((value, q, idx, target))
    _, q, idx, target = max(choices, key=lambda x:x[0])
    return start+q, v['fit_symbol'](idx, target, nclasses*M)

def decide(model, receipt, current_z):
    return receipt.b * model[1][receipt.c*M + current_z]

def confirm(model, batch):
    r, z, s, y, start = batch
    q = model[0]-start
    return float(np.mean(decide(model, r, z[:,q])*s[:,q]*y))

def deploy(seed, world, first, model, generic=False, broken=False):
    """Environment retains latent variables; post-cut policy sees Receipt and z_t only."""
    rng = np.random.default_rng(seed)
    ids, groups, orient, base, extension, code = world
    n = NT
    u = rng.integers(0,v['U'],size=(n,K)); hidden = v['pm'](rng,(n,K))
    trial = v['pm'](rng,(n,K)); switches = v['pm'](rng,(n,K))
    masks = np.where(rng.random((n,K))<(1+v['BETA'])/2,1,-1)
    # Match invention.simulate's RNG consumption exactly, including unused link draws.
    coin = rng.random((n,K)); independent = v['pm'](rng,(n,K))
    link = np.where(coin < float(broken), independent, hidden)
    i,j = first[0]; A,cl = first[1:3]
    pending = {}
    receipt = None
    for t in range(K):
        current = code[t,2*u[:,t]+((link[:,t]*trial[:,t]*masks[:,t])>0)]
        if t==i:
            pending['z'] = current.copy(); pending['s'] = switches[:,t].copy()
        if t==j:
            receipt = Receipt(cl[pending['z']].copy(),
                pending['s']*switches[:,t]*A[pending['z'],current])
            pending.clear()
            del pending
            delay(receipt)
        if model is not None and t==model[0]:
            if generic:
                # Ordinary lookup controller, using exactly the same two inputs.
                table = np.stack([-model[1].reshape(-1,M),model[1].reshape(-1,M)])
                switches[:,t] = table[(receipt.b>0).astype(int),receipt.c,current]
            else:
                switches[:,t] = decide(model,receipt,current)
    a = trial*switches
    i,j,k = ids; c = groups[u[:,i]]
    target = orient[u[:,i]]*base[c,u[:,j]]*extension[c,u[:,k]]
    mean = v['ETA']*target*np.prod((a*hidden)[:,ids],axis=1)
    y = np.where(2*rng.random(n)<1+mean,1,-1)
    return y, switches

def changed_world(rng, world):
    ids, groups, orient, base, extension, code = world
    new = groups.copy()
    x = rng.choice(np.flatnonzero(groups==0)); y = rng.choice(np.flatnonzero(groups==1))
    new[x],new[y] = new[y],new[x]
    assert not np.array_equal(new,groups) and not np.array_equal(new,1-groups)
    return ids,new,v['pm'](rng,v['U']),v['pattern'](rng),v['pattern'](rng),code

def summarize(values):
    a=np.asarray(values,dtype=float)
    return {'mean':float(a.mean()),'se':float(a.std(ddof=1)/np.sqrt(len(a)))}

def run():
    records=[]; alignment=0; failures=0; negative=[]
    for rep in range(W):
        rng=np.random.default_rng([70341,rep])
        world=v['generate'](rng)
        first=v['learn_first'](v['simulate'](rng,world,NA,1))
        assert first is not None
        v['check'](v['simulate'](rng,world,NV,1),v['fixed_second'](first))
        raw=v['simulate'](rng,world,NB,2)
        reference=v['stage_two'](first,raw,'reuse')
        batch=cut(first,raw)
        # Poison and release all prefix observation buffers before stage-two fitting.
        raw[0][:,:first[0][1]+1]=-1; raw[1][:,:first[0][1]+1]=0
        del raw
        model=fit(batch,int(first[2].max()+1))
        assert model[0]==reference[0][0] and np.array_equal(model[1],reference[2])
        valid=cut(first,v['simulate'](rng,world,NV,2))
        val=confirm(model,valid)
        seed=[70341,rep,909]
        ya,aa=deploy(seed,world,first,model)
        yg,ag=deploy(seed,world,first,model,generic=True)
        yr,sr=v['simulate'](np.random.default_rng(seed),world,NT,2,reference[0])[2:4]
        assert np.array_equal(ya,yg) and np.array_equal(aa,ag) and np.array_equal(ya,yr)
        alignment+=1
        bad=changed_world(rng,world)
        monitor=confirm(model,cut(first,v['simulate'](rng,bad,NV,2)))
        trigger=monitor < .25  # Fixed before observing any changed-world outcome.
        before,_=deploy(seed,bad,first,model)
        recovered_first,recovered_model=first,model
        cost=0; published=False; diagnostic=None
        if trigger:
            # The expired buffer is never reopened: acquire NEW raw probes.
            fresh=v['simulate'](rng,bad,NA,1); cost+=NA
            candidate=v['learn_first'](fresh); del fresh
            if candidate is not None:
                check1=v['check'](v['simulate'](rng,bad,NV,1),v['fixed_second'](candidate));cost+=NV
                candidate_model=fit(cut(candidate,v['simulate'](rng,bad,NB,2)),int(candidate[2].max()+1));cost+=NB
                diagnostic=confirm(candidate_model,cut(candidate,v['simulate'](rng,bad,NV,2)));cost+=NV
                if check1>.15 and diagnostic>.15:
                    recovered_first,recovered_model=candidate,candidate_model;published=True
            if not published:
                recovered_model=None;failures+=1
        after,_=deploy(seed,bad,recovered_first,recovered_model)
        records.append(dict(world=rep,stable_success=float(np.mean(ya>0)),
            stable_validation=val,monitor=monitor,trigger=trigger,published=published,
            changed_before=float(np.mean(before>0)),changed_after=float(np.mean(after>0)),
            monitoring_workflows=NV,reacquisition_workflows=cost,
            extra_workflows=NV+cost,extra_probes=(NV+cost)*K,
            classes=int(first[2].max()+1),diagnostic=diagnostic))
        if rep<16:
            # Negative case: no shared latent state. Reacquisition must not guarantee rescue.
            broken=v['simulate'](rng,bad,NA,1,noise=1.)
            c=v['learn_first'](broken)
            negative.append(dict(world=rep,extra_workflows=NA,recompiled=c is not None))
    return dict(worlds=W,delay_events=DELAY,seed=70341,
        exact_training_and_deployment_alignment=alignment,
        retained_past_fields=['c','b'],raw_prefix_poisoned_before_fit=True,
        outcomes={key:summarize([r[key] for r in records]) for key in
            ('stable_success','changed_before','changed_after','extra_workflows','extra_probes')},
        triggered=sum(r['trigger'] for r in records),published=sum(r['published'] for r in records),
        failed_recovery=failures,negative_controls=negative,records=records,
        limitations=['Delay is an irrelevant event stream, not wall-clock latency.',
          'Changed tasks remain in the synthetic two-class family; recovery uses fresh stage-one tasks.',
          'Environment latent arrays persist only inside the simulator, never in the controller receipt.',
          'A generic controller given the same learned tables is exactly equivalent.',
          'Extra costs include monitoring and reacquisition, exclude evaluation-only deployment batches, and count all five probes per workflow.'])

if __name__=='__main__':
    out=run()
    BASE.joinpath('cut_test.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    o=out['outcomes']
    lines=['# 切口、延迟与重新取证验证','',
      f"160 个世界；切口后插入 {DELAY} 个无关事件。阶段二仅接收过去状态 `(c,b)` 及之后的新回执。",
      f"原前缀在训练前置为非法值并释放；训练表、部署动作和结果与同信息通用查表控制器及原实现完全对齐：{out['exact_training_and_deployment_alignment']}/160。",'',
      '| 指标 | 均值 | 世界间标准误 |','|---|---:|---:|']
    for key in ('stable_success','changed_before','changed_after','extra_workflows','extra_probes'):
        lines.append(f"| {key} | {o[key]['mean']:.6f} | {o[key]['se']:.6f} |")
    lines += ['',f"低收益触发 {out['triggered']}/160；新样本重编译并通过独立确认 {out['published']}/160；触发后未恢复 {out['failed_recovery']}。",
      f"负对照：破坏共享隐状态后，16 次额外取证中有 {sum(x['recompiled'] for x in out['negative_controls'])} 次形成候选；每次仍支付 {NA} 个工作流、{NA*K} 次试探。",'',
      '采用固定监测阈值 0.25；重编译接纳阈值 0.15。发现、确认、部署均使用新样本。重编译须重新获取阶段一校准任务，再学习阶段二；它不从已擦除信息恢复真值。',
      '', '限制：延迟为无关事件流，未模拟真实异步系统；改变的任务仍属于可重新学习的两类别合成族。等价控制器完全并列。额外成本包括每个世界 1024 条监测任务及触发后的重新取证，不含仅供评估的部署批次；JSON 保留逐世界代价、未触发及失败结果。',
      '', '复现：Python 3.12 / NumPy 2.5.3，运行 `python -B cut_test.py`。没有修改 invention.py 或既有结果。']
    BASE.joinpath('cut_test.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:out[k] for k in ('exact_training_and_deployment_alignment','outcomes','triggered','published','failed_recovery')},indent=2))
