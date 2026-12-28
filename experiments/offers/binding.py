"""Only the DST input copy is changed. All trace fields are read-only diagnostics."""
from collections import Counter
from hashlib import sha256

from .session import Engine, RuleDST, REF_SYS_DA
from .reference import opportunities, equivalent, takes, slot_key


class Binder(RuleDST):
    policy = ""

    def init_session(self):
        super().init_session()
        self.turn = 0
        self.trace = []
        self.gaps = []
        self.written = {}

    def update(self, user_act=None):
        self.turn += 1
        if self.state.get("terminated"):
            return super().update(user_act)
        before = self.state["belief_state"]
        edited = [list(act) for act in user_act]
        for event in opportunities(self.turn,user_act,before,REF_SYS_DA):
            self.trace.append(event)
            if takes(self.policy,event):
                edited[event.index][3] = event.value
                self.gaps.append(min(self.turn-self.written[p] for p in event.sources))
        result = super().update(edited)
        assert self.state["user_action"] == user_act
        for intent,d,s,v in edited:
            dom = d.lower()
            if intent.lower() != "inform" or dom not in before:
                continue
            k = slot_key(d,s,before,REF_SYS_DA)
            for part in ("semi","book"):
                if k in before[dom][part]:
                    self.written[dom,part,k] = self.turn
                    break
        return result


def build():
    agent = Engine()
    agent.session.sys_agent.dst = Binder()
    return agent


def run(engine,seed,policy,expected=None):
    binder = engine.session.sys_agent.dst
    binder.policy = policy
    row, goal, _, _, _ = engine.roll(seed,"official")
    fingerprint = sha256(goal.encode()).hexdigest()
    if expected:
        assert fingerprint == expected
    summary = {k:row.get(k,0) for k in ("success","complete","book","recall","turns","lookups","done")}
    summary["gaps"] = list(binder.gaps)
    if binder.gaps:
        assert min(binder.gaps)>0
    return fingerprint, summary, binder.trace


def deploy(engine,seed,goal,base,original,policies):
    # Equal choices at every event on one closed-loop path imply identical
    # observations, incl. later opportunities, by deterministic induction.
    left = set(policies)
    results = {}
    cost = Counter()
    current, row, events = "", base, original
    while left:
        for w in sorted(left):
            if equivalent(events,current,w):
                results[w] = row
                left.remove(w)
        if not left:
            break
        current = min(left)
        _,row,events = run(engine,seed,current,goal)
        assert row["gaps"]
        cost.update(runs=1,turns=row["turns"])
    return results, cost


def train_one(engine,seed):
    goal, base, events = run(engine,seed,"")
    rows, cost = [], Counter()
    for i,e in enumerate(events):
        if not e.words:
            continue
        _, r, path = run(engine,seed,(e.turn,e.index),goal)
        assert path[:i+1] == events[:i+1] and len(r["gaps"])==1
        rows.append([e.words,r["success"]-base["success"]])
        cost.update(runs=1,turns=r["turns"])
    words = {w for e in events for w in e.words}
    full, spent = deploy(engine,seed,goal,base,events,words)
    gains = {k:(v["success"]-base["success"],len(v["gaps"])) for k,v in full.items()}
    return dict(seed=seed,goal=goal,base=base["turns"],local=rows,direct=gains,
                single_cost=cost,full_cost=spent)


def test_one(engine,seed,policies):
    goal, base, events = run(engine,seed,"")
    full, spent = deploy(engine,seed,goal,base,events,policies.values())
    return dict(seed=seed,goal=goal,base=base["turns"],cost=spent,
                arms={m:full[p] for m,p in policies.items()})
