"""Sandbox adapter. No real actions. Only the grader reads checker arguments."""

import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

from experiments.latebind.data import live_calls, read, suite, training
from experiments.latebind.paths import propose


@dataclass
class Instance:
    arc: object
    task: object
    operation: object
    grade: object
    actions: list
    logged: tuple
    counter: object

    def write(self, world, i):
        out = json.loads(self.operation(world, **self.actions[i]))
        self.counter["calls"] += 1
        self.counter["tool_errors"] += int("error" in out)

    def terminal(self, world):
        self.counter["checks"] += 1
        return int(self.grade(world.snapshot(), **self.task.checker_args))

    def reset_score(self, word):
        with self.branches([word]) as sandbox:
            return sandbox.score(0, ())

    @contextmanager
    def branches(self, prefixes):
        """Create the already-used branches first. No cloning inside the test."""
        handles, used = [], set()
        sizes = []
        try:
            for word in prefixes:
                w = self.arc.make_world()
                self.counter["worlds"] += 1
                handles.append(w)
                for action in word:
                    self.write(w, action)
                sizes.append(len(w.conn.serialize()))

            def score(i, suffix):
                if i in used:
                    raise RuntimeError("a spent branch cannot be read again")
                used.add(i)
                for action in suffix:
                    self.write(handles[i], action)
                return self.terminal(handles[i])

            yield SimpleNamespace(score=score, sizes=sizes)
        finally:
            for w in handles:
                w.conn.close()


def cases(root, domain, seed, width, counter):
    """Use archived proposals across conditions as a menu, then add distractors."""
    import sys
    sys.path.insert(0, str(root.resolve()))
    try:
        from merit import tools, metrics, d2, d3
    finally:
        sys.path.pop(0)
    module = {"d1": tools, "d2": d2, "d3": d3}[domain]
    rule, _, _ = propose([x for i, x, _ in training(root, domain) if i < 4])
    stage = "phasec" if seed else "phaseb"
    name = ("mini3-" if seed else "")+domain+"-hard"
    records = [(a, b) for a, b in read(root/"runs"/stage/name)
               if b["seed"] == seed and b["condition"] != "C0" and b["dependent"]]
    for arc in suite(root, domain, seed):
        for ep in arc.episodes:
            t = ep.task
            if not t.dependent:
                continue
            calls = [c["args"] for a, b in records if b["task_id"] == t.task_id
                     for c in live_calls(a, t.user_messages[0])
                     if c["name"] == rule.tool and rule.field in c["args"]]
            values = list(dict.fromkeys(row[rule.field] for row in calls))
            raw = tuple(row[rule.field] for row in calls)
            for j in range(1, width+1):
                value = j if isinstance(values[0], int) else f"alternate-{j}"
                if value not in values:
                    values.append(value)
            menu = values[:width]
            random.Random(t.task_id).shuffle(menu)
            actions = [{**calls[0], rule.field: v} for v in menu]
            logged = tuple(menu.index(v) for v in raw if v in menu)
            yield Instance(arc, t, module.TOOL_FUNCS[rule.tool], getattr(metrics, t.checker),
                           actions, logged, counter)
