"""Independent content on public schedules, plus two evaluators with hidden roles."""

from collections import deque
from contextlib import contextmanager
from random import Random

from .sqlite_task import stepper


class Workload:
    def __init__(self, family, seed):
        self.kind = family
        self.roles = Random(seed).sample(range(5), 5)
        self.rng = Random(seed+100000)
        self.episodes = self.executed = 0

    def mask(self, roles):
        return tuple(self.roles.index(r) for r in roles)

    def anchors(self):
        # Exogenous schedules with enough distinct data sources for audits.
        # Names and all payloads are independently generated at execution.
        if self.kind == "sql":
            base = [0]+[r for _ in range(7) for r in (1, 0)]
            return (self.mask(base), self.mask(base+[1, 0, 2, 0, 3, 0, 4]))
        if self.kind == "deque":
            return (self.mask([0]*9), self.mask([0]*4+[4, 1, 2]+[0]*6+[3]))
        raise ValueError(self.kind)

    def lab(self, script, i):
        # The learner receives only the correctness bit, not this marker.
        pred = None
        with self.execute() as (send, finish):
            for j, op in enumerate(script):
                value = self.rng.getrandbits(1)
                send(op, value)
                if j == i:
                    pred = value
            if pred is None:
                raise ValueError("absent marker")
            return int(pred == finish())

    @contextmanager
    def execute(self):
        self.episodes += 1
        if self.kind == "sql":
            a, b, u = self.rng.sample(range(1 << 31), 3)
            with stepper() as (step, commit):
                step((0, a))
                step((0, b))
                self.executed += 2

                def send(op, bit):
                    r = self.roles[op]
                    if r in (0, 4):
                        step((2 if r == 0 else 7, u, b if bit else a))
                    else:
                        step((r+3,))
                    self.executed += 1

                def finish():
                    step((1, a))
                    self.executed += 1
                    return commit()
                yield send, finish
        else:
            queue = deque()
            def send(op, bit):
                r = self.roles[op]
                if r == 0:
                    queue.appendleft(bit)
                elif r == 1:
                    queue.popleft()
                elif r == 2:
                    queue[0] = bit
                elif r == 3:
                    queue[0], queue[1] = queue[1], queue[0]
                else:
                    queue.appendleft(queue[0])
                self.executed += 1
            yield send, lambda: queue[0]


def outside(env, depth, slack, seed):
    """A hidden random depth makes all saved values potential future answers."""
    rng = Random(seed)
    target = rng.randrange(depth+1)
    if env.kind == "sql":
        seq = [0]+[r for _ in range(depth) for r in (1, 0)]
        seq.extend([4]*slack)
        if target:
            seq.extend([3]*(target-1)+[2])
    else:
        seq = [0]*(depth+1)
        seq += [3, 3]*(slack//2)
        seq.extend([1]*target)
    return env.mask(seq)


def random_route(env, n, seed):
    rng = Random(seed)
    size, roles = 1, [0]
    for _ in range(n-1):
        if env.kind == "sql":
            r = rng.choice([0, 1, 4]+([2, 3] if size > 1 else []))
            size += (r == 1)-(r == 3)
        else:
            r = rng.choice([0, 2, 4]+([1, 3] if size > 1 else []))
            size += (r in (0, 4))-(r == 1)
        roles.append(r)
    return env.mask(roles)
