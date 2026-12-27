"""Same dictionary and probes, different choices of representation extensions."""

from collections import Counter
import json

from .learn import verify
from .refine import Planner
from .study import archive_for, new_pair
from .synth import score
from .worlds import retail, sqlite_cases


def run(seeds=12):
    result = {}
    for domain in ("retail", "sqlite"):
        test = retail() if domain == "retail" else sqlite_cases(5, 444, count=16)
        totals, example = {}, {}
        for seed in range(1, seeds+1):
            archive, _ = archive_for(domain, seed)
            for method in ("proof", "depth"):
                plan = Planner(method)
                bill = Counter()
                ask = new_pair(seed, bill) if domain == "retail" else None
                p, checks = verify(archive, ask, budget=8 if ask else 0, planner=plan)
                t = totals.setdefault(method, Counter())
                t.update(bill)
                t["attempts"] += len(plan.trace)
                t["routes"] += len(plan.chosen)
                t["directed"] += sum("added_by_proof" in r for r in plan.trace)
                t["fallback"] += sum("syntax_fallback" in r for r in plan.trace)
                if p:
                    t["issued"] += 1
                    t["program_bytes"] += len(p.binary())
                    t.update(score(p, test))
                if seed == 8:
                    example[method] = dict(trace=plan.trace, queries=checks)
        result[domain] = dict(totals=totals, example=example)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
