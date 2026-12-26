"""Exact record-layout feasibility on public bibliography incidence.
No disambiguation. Names are used as opaque strings only; no names exported.
The frozen anonymized incidence is saved so subsequent retrieval can't change a run.
"""
from pathlib import Path
import json, re, sys
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
HERE=Path(__file__).resolve().parent
DATA=HERE/"incidence.json"

def freeze(source):
    papers={}
    titles={}
    counts=[]
    for d,n in [("_2","phase0/arxiv_phase0.json"),("_3","phase0/arxiv_phase0.json"),
                ("_4","phase3_collision/arxiv_collision.json")]:
        src=source/("credit-representation-coevolution"+d)/n
        rows=json.loads(src.read_text(encoding="utf-8"))
        counts.append(len(rows))
        for r in rows:
            key=re.sub(r"v\d+$","",r["source_id"])
            tokens=set(re.findall(r"[a-z]{3,}",r["title"].lower()))-set("the for from and with via without into are this can that how their what using over through when under between across".split())
            titles.setdefault(key,sorted(tokens))
            papers.setdefault(key,sorted(set(s.strip() for s in r["authors"] if s.strip())))
    names=sorted({s for group in papers.values() for s in group})
    out={k:[names.index(s) for s in v] for k,v in sorted(papers.items()) if v}
    terms=sorted({t for ts in titles.values() for t in ts})
    title_terms={k:[terms.index(t) for t in titles[k]] for k in out}
    DATA.write_text(json.dumps(dict(source_counts=counts,papers=out,terms=title_terms),indent=1)+"\n",encoding="utf-8")

def transpose(rows):
    return [frozenset(i for i,r in enumerate(rows) if x in r) for x in sorted(set.union(*(set(r) for r in rows)))]

def optimize(rows,check_gap=False):
    rows=list(dict.fromkeys(map(frozenset,rows)))
    atoms=set.union(*(set(r) for r in rows))
    # Any nonsingleton record used for a set of old rows can be enlarged to
    # their intersection, never spoiling exact union or existing singletons.
    choices=set(rows)
    while True:
        expanded=choices|{s&r for s in choices for r in rows if len(s&r)>1}
        if len(expanded)==len(choices): break
        choices=expanded
    choices=sorted(choices|{frozenset([x]) for x in atoms},key=lambda x:(len(x),sorted(x)))
    units=np.array([int(len(c)==1) for c in choices])
    ones=np.ones(len(choices))
    supports=[]
    for r in rows:
        ok=[i for i,c in enumerate(choices) if c<=r]
        for x in r: supports.append(tuple(i for i in ok if x in choices[i]))
    supports=list(dict.fromkeys(supports))
    rr,cc=zip(*[(i,j) for i,col in enumerate(supports) for j in col])
    A=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(supports),len(choices)))
    cover=LinearConstraint(A,1,np.inf)
    def solve(cost,*extra):
        res=milp(cost,integrality=ones,bounds=Bounds(0,1),constraints=(cover,)+extra,
                 options={"time_limit":25,"mip_rel_gap":0})
        if res.status==2: return None
        if not res.success: raise RuntimeError(res.message)
        mask=(res.x>.5)
        chosen=[c for i,c in enumerate(choices) if mask[i]]
        assert all(frozenset().union(*(s for s in chosen if s<=r))==r for r in rows)
        return round(cost@mask)
    minimum=solve(ones)
    def ext(b):
        lim=LinearConstraint(ones,-np.inf,b)
        return (solve(units,lim),-solve(-units,lim))
    first=ext(minimum)
    lo,hi=ext(minimum+1)
    # Cardinality only. This does not by itself establish rewrite connectivity.
    tested=sorted({x for x in (lo,lo+1,lo+2,hi-2,hi-1,hi) if lo<=x<=hi})
    if check_gap:
        tested=range(first[1],hi+1)
    costs={str(x):solve(ones,LinearConstraint(units,x,x)) for x in tested}
    report=dict(rows=len(rows),atoms=len(atoms),basis_candidates=len(choices),
                minimum=minimum,at_minimum=first,one_extra=(lo,hi),min_cost_by_selected_counts=costs)
    if check_gap:
        from scipy.sparse import eye, hstack, block_diag
        # Preserve all singleton exposures obtainable on the first optimum.
        # This optimizes both layouts jointly; it is not an arbitrary prior freeze.
        I=eye(len(choices),format='csr')
        zero=I*0
        unit=np.zeros_like(ones)
        cat=np.concatenate
        cons=[LinearConstraint(block_diag((A,A,A*0),format="csr")[:2*A.shape[0]],1,np.inf),
              LinearConstraint(cat([ones,unit,unit]),minimum,minimum),
              LinearConstraint(cat([unit,ones,unit]),0,minimum+1),
              LinearConstraint(cat([units,unit,unit]),first[1],first[1]),
              LinearConstraint(hstack((I,-I,zero),format="csr")[units==1],-np.inf,0),
              LinearConstraint(hstack((I,zero,-I)),0,np.inf),
              LinearConstraint(hstack((zero,I,-I)),0,np.inf)]
        def paired(cost,*extra):
            mask=np.ones(3*len(ones))
            res=milp(cost,integrality=mask,bounds=Bounds(0,1),constraints=cons+list(extra),
                     options={"time_limit":45,"mip_rel_gap":0})
            if not res.success: raise RuntimeError(res.message)
            x,y,z=np.split(res.x>.5,3)
            assert np.all((~(x&(units==1))) | y)
            for m in (x,y):
                layout=[a for flag,a in zip(m,choices) if flag]
                assert all(transmit==r for r in rows
                           for transmit in [frozenset().union(*(a for a in layout if a<=r))])
            return int(units@y),int(sum(x&y))
        keep,_=paired(-cat([unit,units,unit]))
        target,retained=paired(-cat([unit,unit,ones]),LinearConstraint(cat([unit,units,unit]),keep,keep))
        report["both_layouts_optimized"]=dict(locked_singletons=first[1],
            new_singletons=target,records_retained_at_most=retained,
            old_records_replaced_at_least=minimum-retained)
    return report

if __name__=="__main__":
    if sys.argv[1:]:
        if len(sys.argv) != 3 or sys.argv[1] != "--freeze":
            raise SystemExit("Usage: python topology.py [--freeze INPUT_ROOT]")
        freeze(Path(sys.argv[2]))
    d=json.loads(DATA.read_text(encoding="utf-8"))
    papers=list(d["papers"].values())
    entries=transpose(papers)
    grouped=transpose(list(dict.fromkeys(entries)))
    report=dict(source_counts=d['source_counts'],unique_papers=len(papers),
                paper_to_strings=optimize(papers),string_to_papers=optimize(entries),
                paper_to_membership_classes=optimize(grouped),
                control=optimize([[(i+j)%11 for j in (0,1,3)] for i in range(1,11)]))
    assert report['control']['min_cost_by_selected_counts']['2']==12
    title_data=list(d["terms"].values())
    for freq in [2,3,4]:
        from collections import Counter
        ct=Counter(i for r in title_data for i in r)
        frequent=[[i for i in r if ct[i]>=freq] for r in title_data]
        frequent=[r for r in frequent if r]
        report["recurrent_title_terms_"+str(freq)]=optimize(frequent,check_gap=(freq==2))
    print(json.dumps(report,indent=2))
    (HERE/"topology.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
