"""One issued goal and the existing navigator. Progress is independent of the route."""
from hashlib import sha256

from minigrid.utils.baby_ai_bot import BabyAIBot

from experiments.errands.world import Path, compile_task, face, run, split
from .plans import covers, finish, guarantees, indices, select, subsequences


def plan(task, state, mode):
    result = select(task, state, mode)
    if mode != "unsafe":
        assert finish(task, state, result) == 0
        if result:
            assert task.advance(state, guarantees(task)[result[0]]) != state
    if mode == "promise":
        base = guarantees(task)
        cut = next(s for s in subsequences(indices(state))
                   if covers(task, state, [base[i] for i in s]))
        assert result == cut
    return result


def execute(env, seed, mode, pick=plan):
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    task, widths = compile_task(w.instrs)
    desc = (tuple(w.agent_pos), int(w.agent_dir), obs["mission"], widths, task.targets, w.max_steps)
    initial = sha256(w.grid.encode().tobytes()+repr(desc).encode()).hexdigest()
    bot = BabyAIBot(env)
    goals = tuple(reversed(bot.stack))
    assert tuple((g.datum.type, g.datum.color) for g in goals) == task.targets
    bot.stack.clear()
    state, old, head = task.start, None, None
    prev = None
    actions, hits, before, log = bytearray(), [], [], []
    for _ in range(w.max_steps):
        if old != state:
            seq = pick(task, state, mode)
            log.append([len(actions), state, seq])
            if mode == "unsafe":
                # Negative control: equate a promised visit with a completed goal.
                state = sum(1 << i for i in seq)
            old = state
            new = seq[0] if seq else None
            if new != head:
                if head is not None:
                    assert bot.stack[0] is goals[head]
                    bot.stack.pop(0)
                if new is not None:
                    bot.stack.insert(0, goals[new])
                else:
                    bot.stack.clear()
                head = new
        prev = bot.replan(prev)
        if head is not None:
            assert bot.stack and bot.stack[0] is goals[head], (seed, mode, log)
        actions.append(int(prev))
        obs, reward, done, timeout, _ = env.step(prev)
        hit = task.matches(*face(obs))
        hits.append(hit)
        before.append(state)
        state = task.advance(state, hit)
        if mode != "unsafe":
            assert (not state) == (reward > 0), (seed, mode, log)
        if done or timeout:
            return Path(initial, widths, float(reward), bool(timeout), bytes(actions),
                        hits, before, task), log
    raise AssertionError(seed)


def trial(env, seed, force=False):
    ledger = run(env, seed, "ledger")
    task = ledger.program
    paths = {"expert": run(env, seed, "expert"), "ledger": ledger}
    paths["promise"], log = execute(env, seed, "promise")
    executed = set(paths)
    events = []
    for t, state, goals in log:
        ordinary = indices(state)
        if ordinary[0] != goals[0]:
            events.append(dict(step=t, state=state, plan=goals,
                               same=select(task, state, "same")[0],
                               adjacent=select(task, state, "adjacent")[0]))
    for mode in ("same", "adjacent", "unsafe"):
        # If all outputs along the reference trace are unchanged and no
        # obligation was silently erased, every upstream call is identical.
        states = set(ledger.before)
        same = all(select(task, p, mode) == indices(p) if mode == "unsafe" else
                   select(task, p, mode)[0] == indices(p)[0] for p in states)
        if same and not force:
            paths[mode] = ledger
        else:
            path, _ = execute(env, seed, mode)
            if same:
                assert path.actions == ledger.actions and path.reward == ledger.reward
            paths[mode] = path
            executed.add(mode)
    assert len({p.start for p in paths.values()}) == 1
    results = {k: dict(**p.public(), ran=k in executed, vs_g1=split(p, ledger),
                       vs_plan=split(p, paths["promise"])) for k, p in paths.items()}
    return dict(seed=seed, layout=ledger.start, widths=ledger.widths,
                targets=task.targets, visits=log, changed=events, arms=results)
