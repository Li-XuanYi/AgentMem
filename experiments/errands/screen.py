"""Offline candidate search only. This geometry never certifies a shortest path."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import os
import sys

from .run import LEVELS, WORK
from .world import compile_task, setup

RANGES = {"standard":range(460000,468192),"small":range(470000,474096)}
DIRS = ((1,0),(0,1),(-1,0),(0,-1))
LOCAL = WORK.parent / "pairs"


def front(s):
    x,y,d = s
    dx,dy = DIRS[d]
    return (x+dx,y+dy)


def turns(s):
    x,y,d = s
    return (x,y,(d-1)%4),(x,y,(d+1)%4)


def positions(obj):
    for d,(dx,dy) in enumerate(DIRS):
        yield (obj[0]-dx,obj[1]-dy,d)


class Board:
    def __init__(self,w,program):
        self.free, self.doors, self.facts = set(),set(),{}
        self.keys = {1:set(),2:set(),4:set()}
        self.initial = tuple(map(int,w.agent_pos))+(int(w.agent_dir),)
        for x in range(w.width):
            for y in range(w.height):
                tile = w.grid.get(x,y)
                if tile is None or tile.can_overlap():
                    self.free.add((x,y))
                if tile is None:
                    continue
                if tile.type=="door" and not tile.is_locked:
                    self.doors.add((x,y))
                mask = program.matches(tile.type,tile.color)
                if mask:
                    self.facts[x,y] = mask
                    for k in self.keys:
                        if k&mask:
                            self.keys[k].add((x,y))
        self.walk = self.free | self.doors

    def short(self,start,need,limit):
        # Purely a shortlist of potential witnesses, using walks and turns.
        q = [(start,need,None)]
        for step in range(1,limit+1):
            nxt = []
            winners = set()
            for s,remain,first in q:
                branches = list(turns(s))
                if front(s) in self.free:
                    branches.append((*front(s),s[2]))
                for op,new in enumerate(branches):
                    choice = first if first is not None else op
                    hit = self.facts.get(front(new),0)
                    later = 4 if hit&2 else remain
                    if later==4 and hit&4:
                        winners.add(choice)
                    else:
                        nxt.append((new,later,choice))
            if winners:
                return step,sorted(winners)
            q = nxt
        return None,[]

    def options(self,limit):
        for a in sorted(self.keys[1]):
            for state in positions(a):
                if state[:2] not in self.free or self.facts[a]!=1:
                    continue
                yes,left = self.short(state,4,limit)
                if not left:
                    continue
                no,right = self.short(state,6,limit)
                if right and yes < no:
                    yield dict(meet=state,depth=[yes,no],conflict=set(left).isdisjoint(right))


def batch(item):
    label,first,limit = item
    result, stats = [],Counter()
    env = setup(LEVELS[label][0])
    with open(os.devnull,"w") as out, redirect_stdout(out):
        for seed in range(first,first+64):
            env.reset(seed=seed)
            program,widths = compile_task(env.unwrapped.instrs)
            stats.update(seeds=1)
            if widths!=(2,1):
                continue
            stats.update(shape=1)
            board = Board(env.unwrapped,program)
            if not any(m==2 for m in board.facts.values()):
                continue
            stats.update(independent_b=1)
            items = list(board.options(limit))
            if items:
                stats.update(shortlist=1,poses=len(items))
                result.append(dict(seed=seed,items=items))
    env.close()
    return label, stats, result


def main(limit):
    LOCAL.mkdir(parents=True,exist_ok=True)
    jobs = [(k,i,limit) for k,r in RANGES.items() for i in r[::64]]
    result = {k:dict(counts=Counter(),candidates=[]) for k in RANGES}
    with ProcessPoolExecutor(max_workers=int(os.getenv("AGENTMEM_WORKERS","8"))) as pool:
        for j,(label,c,r) in enumerate(pool.map(batch,jobs),1):
            result[label]["counts"].update(c)
            result[label]["candidates"].extend(r)
            if j%32==0:
                print(j,len(jobs),label,dict(result[label]["counts"]),flush=True)
    (LOCAL/f"filter{limit}.json").write_bytes(json.dumps(result).encode())


if __name__=="__main__":
    main(int(sys.argv[1]))
