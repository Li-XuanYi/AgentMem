"""Condition on fresh jobs through a physical match indicator, never a replay."""

import json
import random
from dataclasses import asdict
from fractions import Fraction as F

from experiments.amend.learn import learn
from experiments.amend.sql_fixture import score

from .laws import panel


def truth(events):
    # Only the grader sees the tool names. Event 3 is an inert notification.
    return score("".join("abc"[x] for x in events if x != 3))


def marker(channel, wanted, flags, index, observed, rng):
    """The only recurrent input is the previous set of four flags."""
    live = index == 0 or channel.read(flags)
    match = index >= len(wanted) or observed == wanted[index]
    return channel.write(int(live and match), rng)


class Stream:
    """Each trial is a new random job. The query only controls the marker."""
    def __init__(self, channel, seed, horizon):
        self.jobs = random.Random(seed)
        self.sampler = random.Random(seed + 1)
        self.channel = channel
        self.horizon = horizon
        self.count = self.kept = self.longest = 0

    def ask(self, path):
        wanted = tuple(2*x+b for x, b in path)
        if len(wanted) >= self.horizon:
            raise ValueError("need a gap after the cue")
        self.longest = max(self.longest, len(wanted))
        while True:
            self.count += 1
            # Fresh independent source. Names and expected answers cannot be
            # requested. Only the requested public trial length is configurable.
            events = tuple(self.jobs.randrange(4) for _ in wanted)
            flags = 0
            for i in range(self.horizon):
                x = events[i] if i < len(events) else 3
                flags = marker(self.channel, wanted, flags, i, x, self.sampler)
            # The evaluator sees the inputs. The learner receives only the
            # committed terminal bit and the final panel, even on rejections.
            reward = truth(events)
            if self.channel.read(flags):
                self.kept += 1
                return reward


def update(channel, machine, old, x, rng):
    previous = sum(channel.read(v) << i for i, v in enumerate(old)) if old else 0
    state = machine.move[previous][x//2][x % 2]
    return tuple(channel.write((state >> i) & 1, rng)
                 for i in range((len(machine.move)-1).bit_length()))


def predict(channel, machine, events, rng):
    cells = ()
    for x in events:
        cells = update(channel, machine, cells, x, rng)
    q = sum(channel.read(v) << i for i, v in enumerate(cells))
    return machine.reward[q]


def baseline(events):
    # Explicit task-specific ledger, independent of the SQLite grader.
    pending = shipped = False
    for x in events:
        if x == 0:
            pending = True
        if x == 1:
            pending = False
        if x == 2 and pending:
            shipped = True
    return int(shipped)


def run(seed=904, trials=20, steps=4096):
    c = panel(4, F(1, 3), "decision")
    stream = Stream(c, seed, 32)
    machine = learn(2, stream.ask, depth=2)
    jobs, coins = random.Random(seed+2), random.Random(seed+3)
    totals = {key: [0, 0, 0] for key in ("learned", "ledger", "independent_default")}
    unique = 0
    for _ in range(trials):
        lanes = []
        for _ in range(2):
            early = sorted(jobs.sample(range(steps//3), 12))
            tail = jobs.randrange(steps*3//4, steps)
            events = [3] * steps
            for i in early[:-1]:
                events[i] = jobs.randrange(2)
            events[tail] = 2
            versions = []
            for choice in (0, 1):
                events[early[-1]] = choice
                actual = truth(events)
                got = predict(c, machine, events, coins)
                versions.append((actual, got, baseline(events), 0))
                unique += 1
            assert versions[0][0] != versions[1][0]
            lanes.append(versions)
        for left in lanes[0]:
            for right in lanes[1]:
                for j, key in enumerate(totals, 1):
                    ok = (left[0] == left[j], right[0] == right[j])
                    totals[key][0] += int(all(ok))
                    totals[key][1] += sum(ok)
                    totals[key][2] += sum(row[0] == 0 and row[j] != 0 for row in (left, right))
    tables = (machine.move, machine.reward, asdict(c))
    return dict(seed=seed, trials=stream.count, matching=stream.kept,
                longest_query=stream.longest, training_steps=stream.horizon,
                accepted_calls=machine.trials, states=len(machine.move),
                suffixes=machine.tests, move=machine.move, read=machine.reward,
                horizon=steps, distinct_trials=unique, pairs=4*trials, positions=8*trials,
                columns=["pairs", "items", "new_errors_vs_default"], heldout=totals,
                train_flags=4, deployed_flags=4*(len(machine.move)-1).bit_length(),
                shared_table_bytes=len(json.dumps(tables, separators=(",", ":")).encode()))
