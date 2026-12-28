"""Closed-loop semantic dialogue. Experiments require the separately pinned toolkit."""
from collections import Counter
from copy import deepcopy
import json
import random
import sys

import numpy as np

from .identity import MODES, DOMAINS, EMPTY, issued, project, write, audit, key
from .prepare import verify

ROOT = verify()
sys.path.insert(0,str(ROOT))
from convlab2.dialog_agent import BiSession, PipelineAgent
from convlab2.dst.rule.multiwoz import RuleDST
from convlab2.evaluator.multiwoz_eval import MultiWozEvaluator
from convlab2.policy.rule.multiwoz import RulePolicy
from convlab2.policy.rule.multiwoz.rule_based_multiwoz_bot import booking_info
from convlab2.util.multiwoz.multiwoz_slot_trans import REF_SYS_DA


def booking_domain(inputs, tables, proposal):
    """Resolve the origin of a Booking-Book from this call, not the simulator."""
    if not any(d == "Booking" and i == "Book" for i,d,s,v in proposal):
        return None
    for i,d,s,v in inputs:
        if s in booking_info.get(d,()) and tables.get(d):
            assert all(v == tables[d][0].get("Ref","N/A")
                       for i,t,s,v in proposal if t == "Booking" and i == "Book")
            return d
    raise AssertionError("no booking source")


class Observed(RulePolicy):
    """The unmodified proposal is always generated first, including its random draws."""
    def __init__(self):
        super().__init__(character="sys")
        self.native_query = self.policy.db.query
        self.policy.db.query = self.measured_query

    def measured_query(self,*args,**kwargs):
        self.stats["lookups"] += 1
        return self.native_query(*args,**kwargs)

    def reset(self, mode, seed, erase):
        self.mode, self.erase = mode, erase
        self.memory = EMPTY
        self.rng = random.Random(seed+50_000_000)
        self.stats = Counter()
        self.spoken = {}  # evaluation only: visible row id and emission index
        self.shadow = EMPTY  # audit only, not exposed to the actor
        self.changes = []
        self.offers = []
        self.turn = 0
        for name in ("candidate","recommend_flag","choice","kb_result"):
            self.policy.__dict__.pop(name,None)

    def predict(self,state):
        self.turn += 1
        inputs = state["user_action"]
        proposal = super().predict(state)
        if state.get("terminated"):
            # BiSession still asks for a reply after the user ends. It is
            # not delivered to the user or the evaluator.
            self.stats["post_terminal"] += 1
            return proposal
        tables = self.policy.kb_result
        requested = {(d,s) for i,d,s,v in inputs if i=="Request"}
        booking = booking_domain(inputs,tables,proposal)
        # The official actor sets candidate inside a proposal, even when a
        # booking masks it. Track which call actually set it, then discard.
        hidden = {}
        candidate = self.policy.__dict__.pop("candidate",None)
        if candidate:
            for domain in DOMAINS:
                rows = tables.get(domain,())
                if len(rows)>1 and any(r == candidate for r in rows):
                    hidden[domain] = key(candidate)
        public = issued(proposal,tables)
        self.stats["internal_differences"] += int(hidden != public)
        out, after, uses = project(self.mode,self.memory,proposal,tables,requested,
                                   booking,REF_SYS_DA)
        if self.mode == "official":
            assert out == proposal and self.memory == EMPTY
        names = issued(out,tables)
        omit = self.erase[1] if self.erase and self.turn == self.erase[0] else None
        self.memory = write(self.mode,after,out,tables,rng=self.rng,omit=omit,
                            hidden=hidden if self.mode=="internal" else None,
                            clear=bool(self.erase and self.erase[2]))
        assert len(self.memory) == 3
        # The audit runs only AFTER the intervention and the new write.
        if self.mode == "spoken" and self.erase is None:
            # On the same offered history, did the hidden write reach an
            # actual read before the candidates expired or were replaced?
            alt, valid, reads = project("internal",self.shadow,proposal,tables,requested,
                                        booking,REF_SYS_DA)
            if reads != uses:
                self.stats["internal_read_diff"] += 1
            if alt != out:
                self.stats["internal_reply_diff"] += 1
            self.shadow = write("internal",valid,proposal,tables,hidden=hidden)
        for d in tuple(self.spoken):
            if d in tables and not any(key(r) == self.spoken[d][0] for r in tables[d]):
                self.stats["invalidations"] += 1
                del self.spoken[d]
        checks,missing = audit(out,tables,self.spoken,uses,proposal,booking,requested,REF_SYS_DA)
        self.stats.update(missing)
        self.stats["fields"] += len(checks)
        for d in sorted({r.domain for r in checks}):
            group = [r for r in checks if r.domain==d]
            written = self.spoken[d][1]
            gap = self.turn-written
            assert gap >= 1
            self.stats["reads"] += 1
            self.stats["wrong_row"] += int(any(r.source!=r.expected for r in group))
            self.stats["wrong_value"] += int(any(not r.matches for r in group))
            self.stats["after_one" if gap == 1 else "after_more"] += 1
            for kind, fields in (("ref",("Ref",)), ("contact",("phone","address","postcode"))):
                relevant = [r for r in group if r.field in fields]
                if relevant:
                    self.stats[kind] += 1
                    self.stats[kind+"_bad"] += int(any(not r.matches for r in relevant))
            if any(r.value_changed for r in group):
                self.changes.append((self.turn,d,written))
        for domain,k in names.items():
            self.spoken[domain] = k,self.turn
            self.offers.append((self.turn,domain,k))
        if self.mode=="spoken" and not self.erase:
            assert not self.stats["wrong_row"] and not self.stats["wrong_value"]
        return proposal if self.mode=="official" else out


class Engine:
    def __init__(self):
        random.seed(20190827)
        np.random.seed(20190827)
        self.actor = Observed()
        self.actor.reset("official",0,None)
        system = PipelineAgent(None,RuleDST(),self.actor,None,"sys")
        user = PipelineAgent(None,None,RulePolicy(character="usr"),None,"user")
        self.ev = MultiWozEvaluator()
        self.session = BiSession(system,user,None,self.ev)

    def roll(self, seed, mode, erase=None):
        random.seed(seed)
        np.random.seed(seed)
        actor = self.actor
        actor.reset(mode,seed,erase)
        self.session.init_session()
        # The actor never receives this copy. The evaluator's goal is mutable.
        initial = json.dumps([self.session.user_agent.policy.policy.goal.domains,
                              self.ev.goal],sort_keys=True)
        log, response = [], []
        for t in range(1,41):
            response, observation, done, _ = self.session.next_turn(response)
            log.append((deepcopy(observation),deepcopy(response)))
            if done:
                break
        success = self.ev.task_success() if done else 0
        goal = self.session.user_agent.policy.policy.goal
        row = dict(success=int(success), turns=t, done=int(done), complete=int(goal.task_complete()),
                   book=self.ev.book_rate(), recall=self.ev.inform_F1()[1],
                   offers=len(actor.offers), changed=len(actor.changes), **actor.stats)
        return row, initial, log, actor.offers[:1], actor.changes


def first_split(left,right):
    for t, (x,y) in enumerate(zip(left,right),1):
        assert x[0] == y[0], "user responses diverged before assistant decisions"
        if x[1] != y[1]:
            return t
    assert len(left) == len(right)
    return 0


def case(engine,seed):
    rows, logs = {}, {}
    for mode in MODES:
        row, goal, log, first, changes = engine.roll(seed,mode)
        if mode == "official":
            target, initial = goal, first
        assert goal == target
        if mode == "spoken":
            assert first == initial
            fork = changes[0] if changes else None
        logs[mode] = log
        row["split"] = first_split(logs["official"],log)
        row["initial_diff"] = int(first!=initial)
        rows[mode] = row
    assert rows["spoken"]["split"] == (fork[0] if fork else 0)
    rows["spoken"]["vs_internal"] = first_split(logs["spoken"],logs["internal"])
    rows["spoken"]["vs_sticky"] = first_split(logs["spoken"],logs["sticky"])
    if fork:
        turn,domain,written = fork
        for name,clear in (("erased",False),("cleared",True)):
            treated,goal,log,_,_ = engine.roll(seed,"spoken",(written,domain,clear))
            assert goal == target
            treated["split"] = first_split(logs["spoken"],log)
            assert not treated["split"] or treated["split"] >= turn
            if clear:
                assert treated["split"] == turn and log[turn-1][1] == logs["official"][turn-1][1]
            rows[name] = treated
        rows["spoken"]["write"] = written
        rows["spoken"]["gap"] = turn-written
    return seed, target, rows
