"""Enumerate the exact pinned simulator, retaining every shortest first action."""
from copy import deepcopy
from contextlib import redirect_stdout
import json
import os

from .meet import SYMBOLS, compare
from .run import LEVELS, OUT
from .screen import LOCAL


def exhaustive(start,limit):
    # Every action is simulated, including physically ineffective actions.
    # Node identity is the action prefix, never the physical grid alone.
    visited = [0]*limit
    winners = []
    def walk(w,prefix):
        if winners and len(prefix)>=len(winners[0]):
            return
        if len(prefix)==limit:
            return
        for act,letter in enumerate(SYMBOLS):
            branch = deepcopy(w)
            _,reward,done,truncated,_ = branch.step(act)
            visited[len(prefix)] += 1
            path = prefix+letter
            if reward>0:
                if winners and len(path)<len(winners[0]):
                    winners.clear()
                winners.append(path)
            elif not done and not truncated:
                walk(branch,path)
    walk(start,"")
    if not winners:
        return dict(visited=visited,first=[],depth=None)
    depth = len(winners[0])
    assert all(len(x)==depth for x in winners)
    assert visited[:depth]==[7**d for d in range(1,depth+1)]
    return dict(visited=visited,depth=depth,first=sorted({x[0] for x in winners}),
                solutions=winners)


def try_suffix(w,s):
    branch = deepcopy(w)
    for t,letter in enumerate(s,1):
        _,reward,done,truncated,_ = branch.step(SYMBOLS.index(letter))
        if done or truncated:
            return dict(steps=t,success=int(reward>0),reward=reward)
    return dict(steps=len(s),success=0,reward=0.)


def certify(w1,w0,d):
    assert w1.step_count+d<w1.max_steps
    a = exhaustive(w1,d)
    b = exhaustive(w0,d)
    if a["depth"] is None or b["depth"] is None:
        return dict(covered=False,yes=a,no=b)
    suffix = a["solutions"][0]
    known,missing = try_suffix(w1,suffix),try_suffix(w0,suffix)
    return dict(covered=True,yes=a,no=b,disjoint=set(a["first"]).isdisjoint(b["first"]),
                common_suffix=suffix,with_memory=known,without_prior_visit=missing)


def main():
    filters = {i:json.loads((LOCAL/f"filter{i}.json").read_bytes()) for i in (4,5)}
    data = json.loads((LOCAL/"matched.json").read_bytes())
    for label,items in data.items():
        for x in items:
            if "failure" in x:
                continue
            with open(os.devnull,"w") as sink,redirect_stdout(sink):
                row,yes,no = compare(LEVELS[label][0],x["seed"],x["with_b"],x["without_b"])
                assert all(v==x[k] for k,v in row.items())
                result = certify(yes,no,x["short_depth"])
            x["certification"] = result
            print(label,x["seed"],result,flush=True)
    counts = {i:{k:v["counts"] for k,v in obj.items()} for i,obj in filters.items()}
    out = dict(filters=counts,pairs=data)
    (OUT/"pairs.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
