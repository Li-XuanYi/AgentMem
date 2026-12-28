"""Run the stock expert, optionally changing one decision at the start of B."""
from dataclasses import dataclass, field

from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.envs.babyai.core import verifier as v
from minigrid.utils.baby_ai_bot import BabyAIBot, DisappearedBoxError

from experiments.errands.world import setup

SMALL = "BabyAI-MiniBossLevel-v0"
LARGE = "BabyAI-BossLevel-v0"
VISIT = "BabyAI-GoToSeq-v0"
VERBS = {v.GoToInstr: "goto", v.PickupInstr: "pickup", v.OpenInstr: "open"}
WIDTH = {v.GoToInstr: 1, v.PickupInstr: 3, v.OpenInstr: 2, v.PutNextInstr: 4}
HAND = {"goto": 1, "pickup": 2, "open": 4}


def parse(root):
    if isinstance(root, v.AfterInstr):
        first = root.instr_b
    elif isinstance(root, v.BeforeInstr):
        first = root.instr_a
    else:
        return None
    if (not isinstance(first, v.AndInstr) or type(first.instr_b) not in VERBS
            or first.instr_b.desc.loc is not None):
        return None
    return first


def label(instr):
    desc = instr.desc
    return OBJECT_TO_IDX.get(desc.type), COLOR_TO_IDX.get(desc.color)


def match(cell, target):
    t, c = target
    return (4 <= int(cell[0]) <= 7 and (t is None or t == cell[0])
            and (c is None or c == cell[1]))


def observe(image, action, empty_before, target):
    x = image.shape[0] // 2
    front, held = image[x, -2], image[x, -1]
    face = match(front, target)
    side = any(match(image[z, -1], target) for z in (x-1, x+1))
    return (int(face) | (2 if action == 3 and empty_before and match(held, target) else 0)
            | (4 if action == 5 and face and front[0] == 4 and front[2] == 0 else 0)
            | (8 if side else 0))


def offers(image, target, acts):
    x = image.shape[0] // 2
    for dx, out, back in ((-1, acts.left, acts.right), (1, acts.right, acts.left)):
        cell = image[x+dx, -1]
        if 4 <= cell[0] <= 7:
            yield "look", bool(match(cell, target)), (out, back)
    f = image[x, -2]
    if 5 <= f[0] <= 7 and image[x, -1, 0] == 1:
        yield "lift", bool(match(f, target)), (acts.pickup, acts.drop)
    if f[0] == 4 and f[2] < 2:
        yield "door", bool(match(f, target)), (acts.toggle, acts.toggle)


@dataclass
class Record:
    actions: bytearray = field(default_factory=bytearray)
    opportunities: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    probes: list = field(default_factory=list)
    cut: int = -1
    mask: int = 0
    reward: float = 0.0
    error: str = ""
    timeout: bool = False
    signature: tuple = ()
    original: tuple = ()
    truth: bool = False
    late: bool = False
    jumped: bool = False
    receipt: int = 0

    def cost(self):
        return dict(reward=self.reward, steps=len(self.actions), success=int(self.reward > 0),
                    error=self.error, timeout=int(self.timeout), mask=self.mask)


def physical(w, image, index):
    # Offline audit only. Preserve identity, including distinct identical-looking objects.
    return (tuple(w.agent_pos), int(w.agent_dir), index.get(id(w.carrying), -1),
            w.grid.encode().tobytes(), tuple(index.get(id(o), -1) for o in w.grid.grid),
            image.tobytes())


def run(env, seed, *, skip=False, probe=None, screen=False, rule=None, single=False, stock=False):
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    bot = BabyAIBot(env)
    first = None if stock else parse(w.instrs)
    event_goal = w.instrs if single else first.instr_b if first else None
    target = label(event_goal) if event_goal else None
    verb = VERBS[type(event_goal)] if event_goal else None
    image = obs["image"]
    r = Record()
    prev = None
    if probe is not None:
        ix = {id(o): i for i, o in enumerate(w.grid.grid) if o is not None}
        r.original = (physical(w, image, ix), obs["mission"], w.max_steps)

    if first:
        a = WIDTH[type(first.instr_a)]
        b = WIDTH[type(first.instr_b)]
        block = tuple(reversed(bot.stack))[a:a+b]
        head = block[0]
        original = head.replan_before_action

        def decide():
            assert tuple(reversed(bot.stack))[:b] == block and r.cut == -1
            head.replan_before_action = original
            r.cut = len(r.actions)
            # Only the one-bit receipt or an externally fixed diagnostic decision is read.
            r.jumped = bool(r.receipt) if rule is not None else bool(skip)
            if probe is not None:
                r.signature = (physical(w, image, ix), w.step_count, bot.vis_mask.tobytes(),
                               tuple(type(s).__name__ for s in bot.stack), prev)
            r.truth = first.b_done == "success"  # evaluator only
            if r.jumped:
                del bot.stack[-b:]
                return None
            return original()

        head.replan_before_action = decide

    def advance(act):
        nonlocal image
        empty = image[image.shape[0]//2, -1, 0] == 1
        new, rew, done, timed, _ = env.step(act)
        r.actions.append(int(act))
        image = new["image"]
        r.reward += float(rew)
        r.timeout = bool(timed)
        if target is not None and r.cut < 0:
            bits = observe(image, act, empty, target)
            if rule is not None:
                r.receipt |= int(bool(rule & bits))
            r.mask |= bits
            r.events.append(bits)
        elif first is not None and not r.truth and first.b_done == "success":
            r.late = True
        return done or timed

    def audit():
        return (physical(w, image, ix), first.a_done == "success",
                first.b_done == "success", w.step_count)

    while len(r.actions) < w.max_steps:
        try:
            # With no subgoals, replan() can only emit done. Still execute every native step.
            act = w.actions.done if probe and not bot.stack else bot.replan(prev)
        except (AssertionError, DisappearedBoxError, RecursionError) as exc:
            r.error = type(exc).__name__
            break
        if first and r.cut < 0:
            if screen:
                for op, same, pair in offers(image, target, w.actions):
                    r.opportunities.setdefault((op, same), (len(r.actions), pair))
            if probe is not None and len(r.actions) == probe[0]:
                r.probes.append(audit())
                for extra in probe[1]:
                    if advance(extra):
                        return r
                r.probes.append(audit())
        if advance(act):
            break
        prev = act
    return r
