"""Paired parity with untouched ConvLab-2 objects at the author's 100 seeds."""
from copy import deepcopy
import json
import random
import os

import numpy as np

from .run import WORK
from .prepare import HERE
from .session import BiSession, Engine, MultiWozEvaluator, PipelineAgent, RuleDST, RulePolicy


def main():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    engine = Engine()
    random.seed(20190827)
    np.random.seed(20190827)
    system = PipelineAgent(None,RuleDST(),RulePolicy(character="sys"),None,"sys")
    user = PipelineAgent(None,None,RulePolicy(character="usr"),None,"user")
    ev = MultiWozEvaluator()
    reference = BiSession(system,user,None,ev)
    turns = successes = 0
    for seed in range(100):
        random.seed(seed)
        np.random.seed(seed)
        reference.init_session()
        target = json.dumps([user.policy.policy.goal.domains,ev.goal],sort_keys=True)
        response, path = [], []
        for i in range(40):
            response, u, done, _ = reference.next_turn(response)
            path.append((deepcopy(u),deepcopy(response)))
            if done:
                break
        success = ev.task_success() if done else 0
        row, goal, log, _, _ = engine.roll(seed,"official")
        assert goal == target and log == path and success == row["success"], seed
        assert ev.book_rate() == row["book"] and ev.inform_F1()[1] == row["recall"]
        turns += len(path)
        successes += success
    data = dict(seed_range=[0,99], equal_dialogues=100, equal_turns=turns, successes=successes)
    print(data)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out/"parity.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
