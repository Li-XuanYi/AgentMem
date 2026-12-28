"""Check every reported continuation from gym.make + reset, without copying.

This small verifier is independent of the route generator and search code.
It confirms the positive paths. Exhaustive exclusions are in certify.py.
"""
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import json
import os

import gymnasium as gym
import minigrid
import numpy as np


ROOT = Path(__file__).resolve().parent / "results"
LEVEL = {"standard":"BabyAI-GoToSeq-v0","small":"BabyAI-GoToSeqS5R2-v0"}


def independently(level,row,which,tail):
    env = gym.make(LEVEL[level])
    w = env.unwrapped
    state,_ = env.reset(seed=row["seed"])
    assert state["mission"]==row["mission"]
    mask = set()
    def picture():
        # Cross-check projection by the simulator's inverse view mapping.
        for x in range(w.width):
            for y in range(w.height):
                a,b = w.get_view_coords(x,y)
                if 0<=a<7 and 0<=b<7 and state["image"][a,b,0]:
                    mask.add((x,y))
    picture()
    log = []
    for symbol in row[which]:
        state,r,done,trunc,_ = env.step("LRFPDTX".index(symbol))
        assert not (r or done or trunc)
        picture()
        log.append((symbol,state["image"].tobytes(),state["direction"],state["mission"]))
    assert len(mask)==row["seen"] and len(log)==row["steps"]
    assert tuple(w.agent_pos)==tuple(row["position"]) and w.agent_dir==row["direction"]
    assert w.carrying is None and w.step_count==row["steps"]
    snap = (mask,w.grid.encode().tobytes(),log[-row["observations"]:])
    t = 0
    for t,letter in enumerate(tail,1):
        _,r,done,trunc,_ = env.step("LRFPDTX".index(letter))
        if done or trunc:
            break
    env.close()
    return snap,t,r


def check():
    pairs = json.loads((ROOT/"pairs.json").read_bytes())["pairs"]
    controls = json.loads((ROOT/"control.json").read_bytes())
    stats = Counter()
    for label,items in pairs.items():
        for item in [*items,controls[label]]:
            if "certification" not in item:
                continue
            cert = item["certification"]
            reference = None
            for status,side in (("yes","with_b"),("no","without_b")):
                for tail in cert[status]["solutions"]:
                    snap,t,r = independently(label,item,side,tail)
                    if reference is None:
                        reference = snap
                    assert snap==reference
                    assert t==len(tail)==cert[status]["depth"] and r>0
                    stats["winning_paths"] += 1
            snap,t,r = independently(label,item,"without_b",cert["common_suffix"])
            assert snap==reference and r==0 and t==cert["yes"]["depth"]
            stats["failed_short_paths"] += 1
            stats["pairs"] += 1
    return stats


if __name__=="__main__":
    assert minigrid.__version__=="3.0.0" and gym.__version__=="1.2.2"
    with open(os.devnull,"w") as sink, redirect_stdout(sink):
        counts = check()
    print(counts)
