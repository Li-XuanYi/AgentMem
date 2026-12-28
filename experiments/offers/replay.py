"""Independent post-fit replay without sharing rollouts or exposing audit state."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
import random

from .bind_run import TRAIN, TEST, read, dump
from .fit import fit
from .reference import choose, add, opportunities
from .run import WORK, WORKERS
from .score import OUT


def setup():
    global session, native, simple, audit, evaluator, np
    import numpy as np
    os.chdir(WORK)
    from .session import (BiSession, PipelineAgent, RuleDST, RulePolicy, MultiWozEvaluator,
                          REF_SYS_DA)
    from .binding import build

    class OnlyGate(RuleDST):
        """No event logs, training controls, history reads or source timestamps."""
        def update(self,user_act=None):
            if not self.state.get("terminated"):
                outgoing = deepcopy(user_act)
                for e in opportunities(0,user_act,self.state["belief_state"],REF_SYS_DA):
                    if self.word=="*" or self.word in e.words:
                        outgoing[e.index][3] = e.value
                return super().update(outgoing)
            return super().update(user_act)

    audit = build()
    native, simple = RuleDST(), OnlyGate()
    sys = PipelineAgent(None,native,RulePolicy(character="sys"),None,"sys")
    user = PipelineAgent(None,None,RulePolicy(character="usr"),None,"user")
    evaluator = MultiWozEvaluator()
    session = BiSession(sys,user,None,evaluator)


def bare(seed,word,goal):
    random.seed(seed)
    np.random.seed(seed)
    simple.word = word
    session.sys_agent.dst = simple if word else native
    session.init_session()
    u = session.user_agent.policy.policy.goal
    target = json.dumps([u.domains,evaluator.goal],sort_keys=True)
    assert sha256(target.encode()).hexdigest() == goal
    response, path = [], []
    for t in range(1,41):
        response, obs, done, _ = session.next_turn(response)
        path.append(deepcopy((obs,response)))
        if done:
            break
    metrics = dict(success=int(evaluator.task_success()) if done else 0,
                   book=evaluator.book_rate(),recall=evaluator.inform_F1()[1],
                   complete=int(u.task_complete()),done=int(done),turns=t)
    return metrics,path


def check(args):
    row, policies = args
    seed = row["seed"]
    rng = random.Random(seed+306)
    stats = Counter()
    if policies is None:
        # Every word actually triggered on this original path is run separately.
        words = sorted(row["direct"])
        if not words:
            return stats
        base,_ = bare(seed,"",row["goal"])
        stats.update(train_bases=1,train_turns=base["turns"])
        rng.shuffle(words)
        for word in words:
            m,_ = bare(seed,word,row["goal"])
            assert m["success"]-base["success"] == row["direct"][word][0]
            stats.update(train_words=1,train_turns=m["turns"])
        return stats
    words = sorted(set(policies.values()))
    rng.shuffle(words)
    for word in words:
        metrics, path = bare(seed,word,row["goal"])
        for k,w in policies.items():
            if word==w:
                assert all(row["arms"][k][f]==v for f,v in metrics.items()),(seed,word,k)
        stats.update(test_runs=1,test_turns=len(path))
        if not word:
            for obs,_ in path[:-1]:
                for i,d,s,v in obs:
                    if i=="Inform" and "same" in v.lower().split():
                        stats["literal_"+s.lower()] += 1
        if seed%16==0 or row["arms"]["local"]["gaps"]:
            audit.session.sys_agent.dst.policy = word
            measured,_,log,_,_ = audit.roll(seed,"official")
            assert log == path and all(measured[k]==v for k,v in metrics.items()),(seed,word)
            stats.update(checked_logs=1,checked_turns=len(log))
    return stats


def main():
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("keep assertions on and set PYTHONHASHSEED=0")
    train = read(TRAIN)
    frozen = json.loads((OUT/"fit.json").read_bytes())
    assert frozen == fit(train)
    policies = frozen["policies"]
    test = read(TEST,policies)
    cut = frozen["costs"]["prefix"]
    prefix = train[:cut]
    local = {}
    for r in prefix:
        for words,g in r["local"]:
            for w in words:
                add(local,w,g,1)
    direct = {w for r in prefix for w in r["direct"]}
    assert set(local)==direct
    rows = [(r, None) for r in train]+[(r, policies) for r in test]
    random.Random(49702).shuffle(rows)
    counts = Counter()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=setup) as pool:
        for i,c in enumerate(pool.map(check,rows,chunksize=8),1):
            counts.update(c)
            if i%256==0:
                print(i,len(rows),flush=True)
    counts["candidate_words_in_prefix"] = len(direct)
    counts["local_same_prefix"] = choose(local)
    counts["prefix_local_turns"] = sum(r["single_cost"].get("turns",0) for r in prefix)
    print(dict(counts))
    dump("replay.json",dict(counts))


if __name__=="__main__":
    main()
