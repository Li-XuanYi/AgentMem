"""Pinned MERIT sandbox. This module owns graders and can reset training jobs."""

from collections import Counter, defaultdict
import json
import sys

from experiments.latebind.data import messages, read, suite
from experiments.latebind.firstwrite import aligned


class Teacher:
    def __init__(self, root, domain):
        sys.path.insert(0, str(root.resolve()))
        try:
            from merit import d2, d3, metrics, tools
        finally:
            sys.path.pop(0)
        self.metrics = metrics
        self.api = dict(d1=tools, d2=d2, d3=d3)[domain].TOOL_FUNCS
        self.domain = domain
        self.root = root
        self.count = Counter()
        self.tasks = {}
        self.arcs = {}
        self.streams = {}
        self.primary = {}
        self.calls = defaultdict(list)
        for seed in range(3):
            for arc in suite(root, domain, seed):
                self.arcs[arc.arc_id] = arc
                stream = []
                for e in arc.episodes:
                    task = e.task
                    self.tasks[task.task_id] = task
                    self.primary[task.task_id] = (arc.arc_id, len(stream))
                    stream.extend((s, task.task_id if i == 0 else None)
                                  for i, s in enumerate(task.user_messages))
                self.streams[arc.arc_id] = (seed, stream)
        for sub, name in (("phaseb", domain), ("phasec", "mini3-"+domain)):
            for trace, r in read(root/"runs"/sub/(name+"-hard")):
                if (sub == "phasec") == (r["seed"] == 0):
                    continue
                tid = r["task_id"]
                ref = list(self.tasks[tid].user_messages)
                if r["condition"] == "C0" and messages(trace) != ref:
                    raise ValueError("user text mismatch")
                if sub == "phaseb":
                    first = next(aligned(trace, ref))[2]
                    for c in first:
                        action = (c["name"], c["args"])
                        if action not in self.calls[tid]:
                            self.calls[tid].append(action)

    def grade(self, world, tid):
        self.count["grades"] += 1
        task = self.tasks[tid]
        return bool(getattr(self.metrics, task.checker)(world.snapshot(), **task.checker_args))

    def invoke(self, world, action):
        if action is None:
            return None
        self.count["tools"] += 1
        name, args = action
        raw = self.api[name](world, **args)
        return json.loads(raw)

    def probe(self, tid, actions):
        self.count["resets"] += 1
        world = self.arcs[self.primary[tid][0]].make_world()
        try:
            receipts = [self.invoke(world, a) for a in actions]
            return self.grade(world, tid), receipts
        finally:
            world.conn.close()

    def examples(self):
        """Replay observed proposals independently, without a reference plan."""
        for tid, actions in self.calls.items():
            arc, index = self.primary[tid]
            seed, stream = self.streams[arc]
            assert seed == 0
            if self.probe(tid, [])[0]:
                continue
            for name, args in actions:
                try:
                    ok, _ = self.probe(tid, [(name, args)])
                except (TypeError, KeyError):
                    continue
                if ok:
                    yield tid, ([s for s, _ in stream[:index]], stream[index][0], name, args)
                    break
