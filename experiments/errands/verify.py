"""Post-hoc replay. A stack implementation with one extra Boolean."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import os

from minigrid.utils.baby_ai_bot import BabyAIBot

from .run import LEVELS, OUT, WIDTH, load
from .world import case, compile_task, face, run, setup, split


def matches(goal, seen):
    desc = goal.datum
    return desc.type==seen[0] and (desc.color is None or desc.color==seen[1])


def consume(bot, targets, pair, saved, seen, accept=True):
    """Only the original stack, static target identities, and one Boolean.

    accept is always true at deployment. Changing accept only intervenes
    on the write for B before A, never on an ordinary visit to the front.
    """
    if pair and targets[0] in bot.stack:
        a,b = targets[:2]
        if not matches(a,seen):
            return saved or (accept and matches(b,seen))
        if saved and b in bot.stack:
            bot.stack.remove(b)
        saved = False
    for goal in targets:
        if goal in bot.stack:
            if not matches(goal,seen):
                break
            bot.stack.remove(goal)
    return saved


def bit_run(env,seed,intervention="all",position=-1,trace=False):
    obs,_ = env.reset(seed=seed)
    w = env.unwrapped
    _,widths = compile_task(w.instrs)
    pair = len(widths)==2 and widths[0]==2
    bot = BabyAIBot(env)
    targets = tuple(reversed(bot.stack))
    saved = False
    acts = bytearray()
    prev = None
    # These records are used only by the evaluator, not by consume().
    visits, details = [], []
    for t in range(1,w.max_steps+1):
        prev = bot.replan(prev)
        acts.append(prev)
        obs,reward,done,trunc,_ = env.step(prev)
        seen = face(obs)
        physical = w.grid.get(*w.front_pos)
        if physical is None:
            assert seen[0]=="empty"
        else:
            assert seen==(physical.type,physical.color)
        if pair and targets[0] in bot.stack and not matches(targets[0],seen) and matches(targets[1],seen):
            visits.append((t,tuple(map(int,w.front_pos))))
        if trace:
            details.append(dict(step=t,action=w.actions(prev).name,at=list(map(int,w.agent_pos)),
                                front=list(map(int,w.front_pos)),observed=list(seen)))
        allowed = (intervention=="all" or (intervention=="drop" and position!=t)
                   or (intervention=="only" and position==t))
        saved = consume(bot,targets,pair,saved,seen,allowed)
        if done or trunc:
            break
    return bytes(acts),float(reward),visits,details


def verify(job):
    label, group = job
    env = setup(LEVELS[label][0])
    counts, failures, effects = Counter(),[],[]
    with open(os.devnull,"w") as sink, redirect_stdout(sink):
        for row in group:
            seed = row["seed"]
            full = run(env,seed,"ledger")
            seq,score,visits,_ = bit_run(env,seed)
            counts.update(pairs=1,bit_steps=len(seq),ledger_steps=len(full.actions))
            assert full.start==row["layout"]
            assert full.reward==row["arms"]["ledger"]["reward"]
            if seq!=full.actions or score!=full.reward:
                failures.append(seed)
            d = row["diag"]
            assert len(visits)==d.get("writes",0),seed
            if visits or row["arms"]["expert"]["split"] or seed%64==0:
                check = case(env,seed,force=True)
                for m,a in check["arms"].items():
                    assert all(v==row["arms"][m][k] for k,v in a.items() if k!="run")
                    counts.update(forced_runs=1,forced_steps=a["steps"])
                counts.update(forced_cases=1)
            if not visits:
                continue
            empty,y0,_,_ = bit_run(env,seed,"none")
            counts.update(empty_steps=len(empty),empty_runs=1)
            if y0!=row["arms"]["early"]["reward"] or len(empty)!=row["arms"]["early"]["steps"]:
                counts.update(early_metric_mismatch=1)
            serial = run(env,seed,"early")
            counts.update(control_steps=len(serial.actions))
            if serial.actions!=empty:
                counts.update(early_action_mismatch=1)
            groups = 0
            for i,(t,loc) in enumerate(visits):
                if not i or visits[i-1]!=(t-1,loc):
                    groups += 1
                drop,yd,vd,_ = bit_run(env,seed,"drop",t)
                keep,yk,vk,_ = bit_run(env,seed,"only",t)
                assert vd==vk==visits
                counts.update(positions=1,trial_steps=len(drop)+len(keep),
                              only_diff=int(keep!=seq or yk!=score),
                              drop_diff=int(drop!=(seq if len(visits)>1 else empty)),
                              drop_saved=len(drop)-len(seq),
                              keep_saved=len(empty)-len(keep))
            effects.append(dict(seed=seed,writes=len(visits),blocks=groups,
                                locations=len(set(p for _,p in visits)),
                                times=[t for t,_ in visits],saved=len(empty)-len(seq),
                                delta=score-y0,first_split=split(serial,full)))
    env.close()
    return label,counts,failures,effects


def main():
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("enable assertions and set PYTHONHASHSEED=0")
    work = [(k,load(k,i)) for k,(_,rng) in LEVELS.items() for i in rng[::WIDTH]]
    totals = {k:Counter() for k in LEVELS}
    report = {k:dict(counts=totals[k],mismatches=[],episodes=[]) for k in LEVELS}
    with ProcessPoolExecutor(max_workers=int(os.getenv("AGENTMEM_WORKERS","8"))) as pool:
        for i,(k,c,bad,cases) in enumerate(pool.map(verify,work),1):
            totals[k].update(c)
            report[k]["mismatches"].extend(bad)
            report[k]["episodes"].extend(cases)
            if i%32==0:
                print(i,len(work),k,len(report[k]["mismatches"]),flush=True)
    for k,r in report.items():
        for key,predicate in (("multiple",lambda x:x["writes"]>1),
                              ("multiple_blocks",lambda x:x["blocks"]>1),
                              ("multiple_locations",lambda x:x["locations"]>1)):
            subset = [x for x in r["episodes"] if predicate(x)]
            r[key] = dict(n=len(subset),saved=sum(x["saved"] for x in subset),
                          changed=sum(x["saved"]!=0 for x in subset))
        print(k,dict(r["counts"]))
    (OUT/"verification.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
