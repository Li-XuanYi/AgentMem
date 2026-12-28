"""Attribute changes in final status without using them to train the writer."""
from collections import Counter
from .run import read,save,ROOT,REPORTS,PRIMARY,BUDGETS,native


def states(rows,store,pred):
    for (_,_,gold),found in zip(rows,pred,strict=True):
        if not set(found)<=store:
            raise ValueError("not in store")
        if len(gold)>5:
            yield "large"
        elif not gold<=store:
            yield "missing"
        elif not gold<=set(found):
            yield "unread"
        else:
            yield "complete"


def changes(pred,storage):
    result = []
    start = 0
    for index,rows in enumerate(native.original()):
        table = {m:list(states(rows,set(storage[m][index]),items[start:start+len(rows)]))
                 for m,items in pred.items()}
        result.append({m:dict(Counter(a+"-"+b for a,b in zip(table["cite"],values)))
                       for m,values in table.items()})
        start += len(rows)
    return {m:dict(sum((Counter(r[m]) for r in result), Counter())) for m in pred}


def main():
    result = {}
    for b in BUDGETS:
        storage = read(ROOT/f"archive{b}.json")["stores"]
        pred = read(ROOT/f"picks{b}.json")
        result[f"dense{b}"] = changes({m:[r[:5] for r in rows] for m,rows in pred.items()},storage)
        if b==PRIMARY:
            result["second"] = changes(read(ROOT/"reranked.json"),storage)
    for key,table in result.items():
        ref = read(REPORTS/(key+".json"))["methods"]
        for name,counts in table.items():
            if sum(counts.values())!=1527:
                raise ValueError("cohort size")
            for attr,state in (("correct","complete"),("not_read","unread"),
                               ("not_stored","missing"),("over5","large")):
                if sum(v for k,v in counts.items() if k.split("-")[1]==state)!=ref[name][attr]:
                    raise ValueError("final counts differ")
    save(REPORTS/"flow.json",result)


if __name__=="__main__":
    main()
