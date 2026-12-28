"""Thin interception of the original B subgoal, once, when it becomes current."""
from dataclasses import dataclass
from hashlib import sha256

from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.envs.babyai.core import verifier
from minigrid.utils.baby_ai_bot import BabyAIBot

from experiments.errands.world import compile_task, face
from .rules import observe, step, update


@dataclass
class Branch:
    layout: str
    actions: bytes
    cut: int
    called: bool
    reward: float
    timeout: bool
    empty: bool
    prefix: int
    end: int
    before: int
    hits: list
    taken: bool

    def outcome(self):
        return dict(steps=len(self.actions), reward=self.reward,
                    success=int(self.reward > 0), truncated=int(self.timeout))


def encode(goal):
    kind, color = goal
    return OBJECT_TO_IDX[kind], COLOR_TO_IDX.get(color)


def play(env, seed, mode, *, probe=False, collect=False):
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    program, widths = compile_task(w.instrs)
    start = (tuple(w.agent_pos), int(w.agent_dir), obs["mission"], program.targets,
             widths, w.max_steps)
    layout = sha256(w.grid.encode().tobytes() + repr(start).encode()).hexdigest()
    assert face(obs)[0] in ("empty", "wall")
    bot = BabyAIBot(env)
    goals = tuple(reversed(bot.stack))
    assert tuple((g.datum.type, g.datum.color) for g in goals) == program.targets
    applicable = widths[0] == 2 and (probe or len(widths) == 2)
    single = widths == (1,)
    target = encode(program.targets[int(applicable)])
    actions, hits = bytearray(), []
    state = states = prefix = before = 0
    cut = prev = None
    taken = empty = False
    if applicable and mode != "expert":
        b = goals[1]
        original = b.replan_before_action

        def decide():
            nonlocal cut, prefix, taken
            assert cut is None and goals[0] not in bot.stack and bot.stack[-1] is b
            cut, prefix = len(actions), states
            b.replan_before_action = original
            taken = mode == "omit" or bool(state)
            if taken:
                bot.stack.pop()
                return None
            return original()

        b.replan_before_action = decide
    reward = 0.0
    timeout = False
    for _ in range(w.max_steps):
        prev = bot.replan(prev)
        if not bot.stack:
            assert prev == w.actions.done
            empty = True
            if probe:
                break
        actions.append(int(prev))
        obs, r, done, timeout, _ = env.step(prev)
        reward += float(r)
        if applicable and cut is None:
            if type(mode) is int:
                state = step(state, obs["image"], target, mode)
            elif mode == "hand":
                state = state or bool(program.matches(*face(obs)) & 2)
        # Evaluator: no access from the controller. Read B only after acting.
        if collect and not empty:
            if single or applicable:
                before |= states
                states = update(states, observe(obs["image"], target))
            if applicable:
                primary = w.instrs
                if isinstance(primary, verifier.BeforeInstr):
                    primary = primary.instr_a
                elif isinstance(primary, verifier.AfterInstr):
                    primary = primary.instr_b
                seen = bool(program.matches(*face(obs)) & 2)
                if seen:
                    hits.append(len(actions))
                assert (primary.b_done == "success") == bool(hits), seed
        if done or timeout:
            break
    else:
        raise AssertionError(seed)
    called = cut is not None
    if not called:
        cut, prefix = len(actions), states
    return Branch(layout, bytes(actions), cut, called, reward, bool(timeout), empty,
                  prefix, states, before, hits, taken)
