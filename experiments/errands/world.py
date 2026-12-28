"""One native controller, with alternative rules for deleting completed goals."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import gymnasium as gym
import minigrid
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT
from minigrid.envs.babyai.core import verifier as v
from minigrid.utils.baby_ai_bot import BabyAIBot

from .progress import MODES, Program, decode_stages, replay


def setup(level):
    if (minigrid.__version__,gym.__version__) != ("3.0.0","1.2.2") or v.use_done_actions:
        raise RuntimeError("use MiniGrid 3.0.0, Gymnasium 1.2.2, default action semantics")
    return gym.make(level)


def compile_task(root):
    if isinstance(root, v.BeforeInstr):
        stages = (root.instr_a,root.instr_b)
    elif isinstance(root, v.AfterInstr):
        stages = (root.instr_b,root.instr_a)
    else:
        stages = (root,)
    widths, goals = [], []
    for s in stages:
        items = (s.instr_a,s.instr_b) if isinstance(s,v.AndInstr) else (s,)
        widths.append(len(items))
        for item in items:
            assert isinstance(item,v.GoToInstr) and item.desc.loc is None
            goals.append((item.desc.type,item.desc.color))
    return Program(decode_stages(widths),tuple(goals)),tuple(widths)


def face(obs):
    image = obs["image"]
    t,c,_ = image[image.shape[0]//2,-2]
    return IDX_TO_OBJECT[int(t)], IDX_TO_COLOR[int(c)]


def retire(bot, slots, pending):
    # Only remove original goal objects. Leave transient navigation and
    # exploration subgoals untouched, including those with a similar label.
    bot.stack[:] = [g for g in bot.stack if g not in slots or (pending & slots[g])]


@dataclass
class Path:
    start: str
    widths: tuple
    reward: float
    truncated: bool
    actions: bytes
    hits: list
    before: list
    program: Program

    def public(self):
        return dict(reward=self.reward,steps=len(self.actions),success=int(self.reward>0),
                    truncated=int(self.truncated))


def run(env, seed, mode, omit=-1):
    """The upstream bot receives the previous action, including after exploration."""
    obs,_ = env.reset(seed=seed)
    w = env.unwrapped
    program,widths = compile_task(w.instrs)
    assert face(obs)[0] in ("empty","wall"), (seed,face(obs))
    # Evaluation-only reset check. This fingerprint is never passed to the bot.
    desc = (tuple(w.agent_pos),int(w.agent_dir),obs["mission"],widths,program.targets,w.max_steps)
    initial = sha256(w.grid.encode().tobytes()+repr(desc).encode()).hexdigest()
    bot = BabyAIBot(env)
    slots = {g:1<<i for i,g in enumerate(reversed(bot.stack))}
    assert tuple((g.datum.type,g.datum.color) for g in slots) == program.targets
    pending = program.start
    actions, hits, before = bytearray(), [], []
    prev, total = None, 0.
    for step in range(1,w.max_steps+1):
        prev = bot.replan(prev)
        actions.append(int(prev))
        obs,reward,done,trunc,_ = env.step(prev)
        total += float(reward)
        hit = program.matches(*face(obs))
        before.append(pending)
        hits.append(hit)
        if mode != "expert":
            old = pending
            pending = program.advance(old,hit,mode,step==omit)
            if pending!=old:
                retire(bot,slots,pending)
            if mode == "ledger":
                assert pending == replay(widths,hits), (seed,step)
                assert (pending == 0) == (reward>0), (seed,step)
        if done or trunc:
            break
    assert done or trunc
    return Path(initial,widths,total,trunc,bytes(actions),hits,before,program)


def split(x,y):
    for t,(a,b) in enumerate(zip(x.actions,y.actions),1):
        if a!=b:
            return t
    assert x.actions==y.actions and x.reward==y.reward
    return 0


def diagnose(full):
    """Times are one-based observation/action numbers. Only group one
    can impose a later revisit to an already satisfied goal."""
    status = Counter()
    if full.widths[0]!=2 or len(full.widths)!=2:
        return status
    status["eligible"] = 1
    for t,(p,h) in enumerate(zip(full.before,full.hits,strict=True),1):
        if not p&1:
            break
        if h&1:
            status["close"] = t
            status["both"] = int(bool(h&2))
            break
        if h&2:
            if not status["first"]:
                status["first"] = t
            status["last"] = t
            status["writes"] += 1
    if status["first"] and status["close"]:
        status["age"] = status["close"]-status["last"]
        status["oldest"] = status["close"]-status["first"]
    return status


def case(env,seed,force=False):
    paths = {m:run(env,seed,m) for m in ("expert","ledger")}
    full = paths["ledger"]
    info = diagnose(full)
    omit = info["first"] or -1
    actual = {"expert","ledger"}
    for mode in MODES[2:]:
        # Exact reuse only if the complete ledger never differs at any step.
        same = all(full.program.advance(p,h,mode,t==omit) == full.program.advance(p,h)
                   for t,(p,h) in enumerate(zip(full.before,full.hits,strict=True),1))
        if same and not force:
            paths[mode] = full
        else:
            other = run(env,seed,mode,omit)
            if same:
                assert other.actions == full.actions and other.reward==full.reward
            actual.add(mode)
            paths[mode] = other
    assert len({p.start for p in paths.values()})==1
    row = dict(seed=seed,layout=full.start,widths=full.widths,diag=info,arms={})
    for k,p in paths.items():
        row["arms"][k] = dict(**p.public(),run=int(k in actual),split=split(p,full))
    return row
