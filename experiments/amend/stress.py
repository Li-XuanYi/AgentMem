"""Out-of-design transition tables and a delayed event missed by finite training."""

import json
import random
from collections import deque
from itertools import product
from pathlib import Path

from .compiler import SearchLimit, compile_rule
from .learn import Machine, learn


def separator(a, b):
    todo = deque([(0, 0, ())])
    seen = set()
    while todo:
        v, w, path = todo.popleft()
        if (v, w) in seen:
            continue
        seen.add((v, w))
        if a.reward[v] != b.reward[w]:
            return path
        for x, bit in product(a.letters, (0, 1)):
            todo.append((a.move[v][x][bit], b.move[w][x][bit], path + ((x, bit),)))
    return None


def stress():
    rng = random.Random(99173)
    rows = []
    for size in (3, 4, 5):
        for _ in range(8):
            transitions = tuple(tuple((rng.randrange(size), rng.randrange(size))
                                      for _ in range(2)) for _ in range(size))
            true = Machine(transitions, tuple(i % 2 for i in range(size)))
            m = learn(2, lambda path: true.reward[true.run(path)], depth=2)
            failure = separator(true, m)
            limited = False
            try:
                p, report = compile_rule(m, max_nodes=5000)
            except SearchLimit:
                limited, p, report = True, None, {'examples': {}}
            rows.append(dict(size=size, limited=limited, states=len(m.move), calls=m.trials,
                             first_mismatch=failure, accepted=p is not None,
                             witness=report["examples"].get("loss")))
    trap = learn(2, lambda path: int(len(path) >= 12))
    return dict(seed=99173, per_check_limit=5000, rows=rows, total=len(rows),
                inconclusive=sum(r["limited"] for r in rows),
                rejected=sum(not r["limited"] and not r["accepted"] for r in rows),
                wrong_model=sum(r["first_mismatch"] is not None for r in rows),
                accepted=sum(r["accepted"] for r in rows),
                false_confidence=sum(r["accepted"] and r["first_mismatch"] is not None for r in rows),
                hidden_delay=dict(first_mismatch=12, trained_states=len(trap.move),
                                  calls=trap.trials, accepted=compile_rule(trap)[0] is not None,
                                  predicted=trap.reward[trap.run([(0, 0)]*12)], true=1))


if __name__ == "__main__":
    data = stress()
    Path(__file__).with_name("stress.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in data.items() if k != "rows"})
