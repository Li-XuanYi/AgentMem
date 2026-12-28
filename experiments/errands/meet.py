"""Find two histories. Every physical action and every comparison is replayed."""
from collections import deque
from contextlib import redirect_stdout
import json
import os

import numpy as np
from .run import LEVELS
from .screen import Board, LOCAL, front, turns
from .world import setup, compile_task, face

# The actual action numbers in the pinned release.
SYMBOLS = "LRFPDTX"


def walk(board,pose,stop=None):
    paths = {pose:""}
    queue = deque([pose])
    while queue:
        s = queue.popleft()
        if s==stop:
            continue
        l,r = turns(s)
        f = (*front(s),s[2])
        for op,dest in (("L",l),("R",r),("F",f)):
            if dest in paths or dest[:2] not in board.walk:
                continue
            if dest!=stop and board.facts.get(front(dest),0)&3:
                continue
            paths[dest] = paths[s]+op
            queue.append(dest)
    return paths


def candidates(board,meet):
    # No gate has been touched when the histories diverge. Face B on one
    # side then turn back, or face a different cell then turn back.
    for fork,path in walk(board,board.initial).items():
        masks = tuple(board.facts.get(front(s),0)&3 for s in turns(fork))
        if masks not in ((2,0),(0,2)):
            continue
        yes,no = ("LR","RL") if masks[0]==2 else ("RL","LR")
        routes = walk(board,fork,meet)
        if meet not in routes:
            continue
        # Take a common detour to a distant reachable orientation before A.
        # Prefer long observation windows. No idle or blocked forward actions.
        for waypoint in sorted(routes,key=lambda s:(-len(routes[s]),s)):
            if waypoint==meet:
                continue
            back = walk(board,waypoint,meet).get(meet)
            if not back:
                continue
            tail = routes[waypoint]+back
            if len(tail)>=16 and tail.count("F")>=6:
                yield path,yes,no,tail


def remember(w,obs,history):
    im = obs["image"]
    size = im.shape[0]
    forward,right = w.dir_vec,w.right_vec
    top = w.agent_pos + (size-1)*forward - (size//2)*right
    for i,j in zip(*np.nonzero(im[:,:,0]),strict=True):
        x,y = top-j*forward+i*right
        if 0<=x<w.width and 0<=y<w.height:
            history.add((int(x),int(y)))


def arrive(level,seed,letters,expand=False):
    w = setup(level).unwrapped
    obs,_ = w.reset(seed=seed)
    program,widths = compile_task(w.instrs)
    assert widths==(2,1) and len(w.actions)==7
    assert "".join(a.name[0] for a in w.actions)=="lrfpdtd"
    seen,trace,actions,hits = set(),[],[],[]
    remember(w,obs,seen)
    def move(op):
        assert op in "LRFT"
        if op=="T":
            door = w.grid.get(*w.front_pos)
            assert door and door.type=="door" and not door.is_open and not door.is_locked
        prev = tuple(w.agent_pos)
        obs,reward,done,trunc,_ = w.step(SYMBOLS.index(op))
        assert not (reward or done or trunc) and w.carrying is None
        if op=="F":
            assert prev!=tuple(w.agent_pos)
        remember(w,obs,seen)
        actions.append(op)
        hits.append(program.matches(*face(obs)))
        trace.append((op,obs["image"].tobytes(),int(obs["direction"]),obs["mission"]))
    for op in letters:
        if expand and op=="F":
            cell = w.grid.get(*w.front_pos)
            if cell and cell.type=="door" and not cell.is_open:
                move("T")
        move(op)
    return w,seen,trace,"".join(actions),hits


def compare(level,seed,a,b,expand=False,extra=0):
    left,seen,x,p,h = arrive(level,seed,a,expand)
    right,other,y,q,g = arrive(level,seed,b,expand)
    assert len(p)==len(q) and sum(aa!=bb for aa,bb in zip(p,q,strict=True))==2
    k = len(h)-1-extra
    assert not any(v&1 for v in h[:k]+g[:k]) and h[k]==g[k]==1
    assert not any(v&6 for v in h[k+1:]+g[k+1:])
    assert sum(bool(v&2) for v in h)==1 and not any(v&2 for v in g)
    assert left.mission==right.mission and left.step_count==right.step_count
    assert left.agent_dir==right.agent_dir and tuple(left.agent_pos)==tuple(right.agent_pos)
    assert left.carrying is None and right.carrying is None
    assert np.array_equal(left.grid.encode(),right.grid.encode())
    count = 0
    for j in range(1,len(x)+1):
        if x[-j]!=y[-j]:
            break
        count += 1
    assert count>=16
    if seen!=other:
        return None
    record = dict(seed=seed,mission=left.mission,with_b=p,without_b=q,observations=count,
                  equal_tail_actions=len(p)-max(i for i,(u,v) in enumerate(zip(p,q),1) if u!=v),
                  position=list(map(int,left.agent_pos)),direction=int(left.agent_dir),
                  seen=len(seen),area=left.width*left.height,steps=len(p),limit=left.max_steps,
                  b_step=next(i for i,v in enumerate(h,1) if v&2))
    assert record["equal_tail_actions"]>=16
    return record,left,right


def search(level,entry):
    seed = entry["seed"]
    w = setup(level).unwrapped
    w.reset(seed=seed)
    board = Board(w,compile_task(w.instrs)[0])
    attempts = 0
    for candidate in entry["items"]:
        for path,yes,no,tail in candidates(board,tuple(candidate["meet"])):
            attempts += 1
            item = compare(level,seed,path+yes+tail,path+no+tail,True)
            if item:
                return dict(**item[0],attempts=attempts,short_depth=max(candidate["depth"]))
            if attempts>=32:
                return dict(seed=seed,attempts=attempts,failure="view mismatch up to search limit")
    return dict(seed=seed,attempts=attempts,failure="no matched route within search")


def main():
    data = json.loads((LOCAL/"filter5.json").read_bytes())
    checked = {}
    for label,item in data.items():
        checked[label] = []
        for r in item["candidates"]:
            with open(os.devnull,"w") as sink, redirect_stdout(sink):
                x = search(LEVELS[label][0],r)
            print(label,x,flush=True)
            checked[label].append(x)
    (LOCAL/"matched.json").write_bytes(json.dumps(checked).encode())


if __name__=="__main__":
    main()
