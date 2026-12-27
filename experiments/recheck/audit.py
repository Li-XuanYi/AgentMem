"""Independent semantic verification and long, held-out streams."""

from collections import deque
from dataclasses import asdict
from json import dumps
from random import Random

from .learn import Policy, Program, Search
from .upgrade import conflict, install, renewable, step
from .world import Trials, apply, config, mode, result


def verify(program, order):
    seen = {}
    todo = deque([(0, 2, None)])
    by_mode = {}
    while todo:
        state, default, local = todo.popleft()
        key = (state, default, local)
        if key in seen:
            continue
        current = default if local is None else local
        choice = program.choices[state]
        if by_mode.setdefault(current, choice) != choice:
            raise AssertionError("One-to-one mapping expected in this pilot")
        seen[key] = current
        for i, op in enumerate(order):
            d = op if op < 3 else default
            l = local if op < 3 else (op - 3 if op < 6 else None)
            todo.append((program.rows[state][i], d, l))
    policies = [program.policies[by_mode[i]] for i in range(3)]
    tail = set()
    for rule, p in enumerate(policies):
        todo = deque((u, u, 0) for u in range(2))
        while todo:
            x, u, odd = todo.popleft()
            key = (rule, x, u, odd)
            if key in tail:
                continue
            tail.add(key)
            for r in range(2):
                y = step(p, x, r)
                if p.read(y) != result(rule, u, odd ^ r, r):
                    raise AssertionError((key, r))
                todo.append((y, u, odd ^ r))
    return policies, [len(seen), len(tail)]


def check_joint(joint, tasks):
    todo = deque((joint.entry[u], u, 0) for u in range(2))
    seen = set()
    while todo:
        x, u, odd = todo.popleft()
        if (x, u, odd) in seen:
            continue
        seen.add((x, u, odd))
        for r in range(2):
            y = step(joint, x, r)
            if joint.labels[y] != tuple(result(t, u, odd ^ r, r) for t in tasks):
                raise AssertionError((x, u, odd, r))
            todo.append((y, u, odd ^ r))
    return len(seen)


def repair(policies):
    direct, last, changing = policies
    old = install(last, direct)
    mask = sum(x[0] << i for i, x in enumerate(old.labels))
    keep_cue = Policy(old.a, old.b, mask)
    if old.entry != (0, 1):
        raise ValueError("Remap entry states before running this audit")
    new = install(last, changing)
    return dict(lost=conflict(last, changing), remembered=conflict(keep_cue, changing),
                repeat=renewable(keep_cue, changing), old=asdict(old), new=asdict(new),
                reachable=[check_joint(old, [1, 0]), check_joint(new, [1, 2])])


def heldout(seed, order, program, policies, n=4096):
    rng = Random(seed + 2077)
    scores = dict(learned=0, latest=0, last_only=0, fixed=0,
                  repairs=0, regressions=0, root_changes=0)
    for i in range(48):
        ini = config()
        s, latest = 0, 2
        for j in range(2048):
            # Prefix semantics never enter the learned program.
            if j == 0:
                op = 3 + i % 3
            elif j == 2046:
                op = (i + 1) % 3
            elif j == 2047:
                op = 6 if i % 2 else rng.randrange(3)
            else:
                op = rng.randrange(3)
            apply(ini, op)
            if op != 6:
                latest = op % 3
            s = program.rows[s][order.index(op)]
            if j % 37 == 36:
                s = bytes([s])[0]
        actual = mode(ini)
        scores["root_changes"] += actual != i % 3
        picked = program.choices[s]
        u = rng.getrandbits(1)
        x = y = u
        ones = 0
        # The hand-coded reference knows the true interface semantics.
        manual = u
        for j in range(n):
            last = rng.getrandbits(1)
            ones += last
            if actual == 2:
                manual ^= last
            elif actual == 1:
                manual = last
            for pos, e in enumerate((last, last ^ 1)):
                p = program.policies[picked]
                x = (p.a, p.b)[e][x]
                ref = policies[latest]
                y = (ref.a, ref.b)[e][y]
                if (2*j + pos + 1) % 37 == 0:
                    picked, x = bytes([picked, x])
        label = result(actual, u, ones, last)
        right = program.policies[picked].read(x) == label
        base = policies[latest].read(y) == label
        scores["learned"] += right
        scores["latest"] += base
        scores["last_only"] += last == label
        scores["fixed"] += manual == label
        scores["repairs"] += right and not base
        scores["regressions"] += base and not right
    return scores


def study(seed):
    trials = Trials(seed)
    learner = Search(trials.prepare, checks=96)
    program, changes = learner.fit(7)
    program = Program.unpack(program.pack())
    policies, reached = verify(program, trials.order)
    return dict(seed=seed, order=trials.order, calls=learner.total, blocks=trials.blocks,
                cached_words=len(learner.memo), memo_bytes=len(dumps(
                    list(learner.memo.items()), separators=(",", ":")).encode()),
                report=learner.report, changes=changes, states=len(program.rows),
                program=asdict(program), program_bytes=len(program.pack()),
                reach=reached, intervention=repair(policies),
                heldout=heldout(seed, trials.order, program, policies))


if __name__ == "__main__":
    print(dumps([study(s) for s in (17, 43, 91)], indent=2))
