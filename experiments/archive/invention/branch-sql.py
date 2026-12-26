"""Anonymous deterministic SQLite replay. Only question-level aggregates leave the runner."""
import sqlite3
from collections import deque
from itertools import combinations_with_replacement, combinations
from pathlib import Path
import json
from branch import Compiler, holds, width, Machine, population, np

SQL = ("UPDATE t SET v=(v+1)%3", "UPDATE t SET v=0 WHERE v=1", "DELETE FROM t WHERE v=2")
CHECK="SELECT CASE WHEN SUM(v=2)>SUM(v=0) THEN 1 ELSE -1 END FROM t"
db = sqlite3.connect(':memory:')
db.execute('CREATE TABLE t(v INTEGER NOT NULL CHECK(v BETWEEN 0 AND 2))')
def reset(start):
    db.execute('DELETE FROM t')
    db.executemany('INSERT INTO t VALUES(?)',[(v,) for v in start])

def graph(start):
    # Build the simulator cache by actually executing each state/action pair.
    names={start:0}
    pending=deque([start])
    table=[]
    while pending:
        cur=pending.popleft()
        row=[]
        for sql in SQL:
            reset(cur)
            db.execute(sql)
            dest=tuple(z[0] for z in db.execute('SELECT v FROM t ORDER BY v'))
            if dest not in names:
                names[dest]=len(names)
                pending.append(dest)
            row.append(names[dest])
        table.append(tuple(row))
    return Machine(tuple(table))

def score(start):
    reset(start)
    return db.execute(CHECK).fetchone()[0]

def layout(C):
    # Scheduled before any unknown type or outcome is revealed.
    probes=set(C.questions)
    C.residuals(lambda q: probes.add(q) or 0)
    return tuple(sorted(probes))

def collect(questions, roots):
    # Simulator private data. One stratum per question; exact empirical population.
    # Each start belongs only to its own job. Repeated values mean fresh copies.
    reports={}
    for q in questions:
        n=sy=0
        for g,start in roots:
            bit=holds(g,q)
            # At the cut only bit and public group remain in the reporting channel.
            # The external verifier, not the reader, owns the original SQL snapshot.
            y=score(start)
            n+=bit
            sy+=bit*y
        reports[q]=(n,sy)
    return reports

def blind(C,reports):
    # No roots, machines of new types, scores by template or raw data available.
    r,_=C.residuals(lambda q:reports[q][0])
    mismatch={}
    for val,i,term in r:
        if val: mismatch.setdefault(i,term)
    plain=np.array([reports[q] for q in C.questions],dtype=object)
    previous=C.U@plain
    subtraction=np.zeros_like(previous)
    for i,t in mismatch.items():
        for coef,q in zip(C.U[i],C.questions):
            if coef:subtraction[i]+=coef*np.array(reports[q+(t,)],dtype=object)
    updated=np.vstack((previous-subtraction,subtraction.sum(axis=0)))
    assert np.array_equal(updated.sum(axis=0),plain[-1])
    return previous,updated,mismatch,sum(v!=0 for v,i,e in r)

def costs(qs,n):
    steps=[sum(map(len,{w for u,v,_ in q for w in (u,v)})) for q in qs]
    return dict(groups=len(qs),jobs=len(qs)*n,paths=sum(map(width,qs))*n,
                sql_tool_steps_uncached=sum(steps)*n,max_paths=max(map(width,qs)),
                max_tool_steps=max(steps))

def run():
    T=list(combinations_with_replacement(range(3),4))
    G=[graph(t) for t in T]
    old=(0,1,3,5,10,14)
    prior=[G[i] for i in old]
    C=Compiler(len(SQL),population(prior))
    assert C.n==6
    P=layout(C)
    ids=[G.index(t) for t in C.types] # evaluation only
    unseen=[i for i,g in enumerate(G) if g not in prior and G.index(g)==i]
    assert len(unseen)==6
    alias=6
    assert G[alias]==G[1]
    base=[i for i,m in zip(old,[3,2,1,1,2,1]) for _ in range(m)]
    saved={}
    def measure(extras):
        jobs=base+list(extras)
        reports=collect(P,[(G[i],T[i]) for i in jobs])
        if extras==[8]*4:
            saved['group_sums']=[reports[q] for q in P]
        prev,post,mis,nz=blind(C,reports)
        # Evaluation outside blind(). Last line aggregates all unseen profiles.
        truth=np.zeros_like(post)
        for i in jobs:
            k=C.types.index(G[i]) if G[i] in prior else C.n
            truth[k]+=np.array([1,score(T[i])],dtype=object)
        err=abs(post-truth).sum(axis=0)
        drift=abs(prev-truth[:-1]).sum(axis=0)
        return dict(extra=list(extras),jobs=len(jobs)*len(P),drift=drift.tolist(),
            error=err.tolist(),old=prev.tolist(),patched=post.tolist(),truth=truth.tolist(),
            mismatches=nz,selected=mis)
    tests={i:measure([i]*4) for i in unseen}
    assert all(not any(v['error']) for v in tests.values())
    check=measure([])
    assert not check['mismatches'] and not any(check['error'])
    # No amount of equality probing can separate two SQL templates with the same graph.
    # A different pair of aliased templates does yield opposite scores.
    assert G[2]==G[9] and score(T[2])==-score(T[9])
    alias_test=measure([alias]*4)
    assert not alias_test['mismatches']
    dual=[measure([u]*2+[v]*2) for u,v in combinations(unseen,2)]
    chosen=tests[8]
    weight=(C.U@np.array([holds(G[8],q) for q in C.questions])).tolist()
    out=dict(sqlite=sqlite3.sqlite_version,actions=SQL,verifier=CHECK,
           template_count=len(T),graph_count=len(set(G)),old_ids=ids,old_K=C.n,
           old_counts=[base.count(i) for i in ids],U=C.U.tolist(),
           root_tables=[dict(id=i,start=t,score=score(t),states=len(G[i].trans),
              equivalent_id=G.index(G[i])) for i,t in enumerate(T)],
           build=costs(C.log,len(old)),archive=costs(P,len(base)+4),
           sqlite_cache_actions=sum(len(g.trans)*len(SQL) for g in G),
           example_weight=weight,unchanged=check,single=tests,alias=alias_test,
           double=dual,double_failures=sum(any(v['error']) for v in dual),
           total_verifier_jobs=sum(x['jobs'] for x in [*tests.values(),check,alias_test,*dual]))
    db.close()
    out['example_archive']=saved
    # After closing SQLite, replay the aggregate-only archive. Its order was fixed
    # from C before collection. No latent IDs enter the decoder.
    archived=json.loads(json.dumps(saved))
    old_read,re_read,_,_=blind(C,dict(zip(P,archived['group_sums'])))
    assert old_read.tolist()==chosen['old'] and re_read.tolist()==chosen['truth']
    print('old ids',ids,'unseen',unseen,'weight',weight)
    print('build',out['build'],'archive',out['archive'],'physical cache',out['sqlite_cache_actions'])
    print('single',chosen)
    print('failed',out['double_failures'],'total verifier',out['total_verifier_jobs'])
    print('counterexample',next((v for v in dual if any(v['error'])),None))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':run()
