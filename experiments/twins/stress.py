"""Post-review tests. Shift all events at once, or remove closure and its pruning."""

from itertools import permutations
import argparse
import json
from pathlib import Path

from .arity import Aggregate, identity
from .cancel import run
from .joint import learn, monitor
from .trial import World


def tri(order, shift):
    labels = tuple((i-shift) % 3 for i in order)
    return World(tuple(tuple((s+x) % 3 for x in labels) for s in range(3)),
                 ((1, 0), (0, 1), (0, 0)), 0, labels)


def changes():
    records = []
    for i, order in enumerate(permutations(range(3))):
        old, out, jobs, calibration = learn(tri(order, 0), 30100+i)
        neutral = old[0].index(0)
        for shift in range(3):
            env = tri(order, shift)
            failures, checks = monitor(old, env, 31100+3*i+shift)
            lab = Aggregate(env, 32100+3*i+shift, raw=True)
            # Match the 3 x 128 x 2 trajectory bill of the pair-only monitor.
            # No hits means that the old identity has not been certified.
            hits = lab.count([(j,) for j in range(3)], identity(3, neutral), 256)
            mismatch = []
            for length in (128, 129):
                pairs = {(0, 0)}
                for _ in range(length):
                    pairs = {(old[s][a], env.transitions[t][a]) for s, t in pairs for a in range(3)}
                mismatch.append(sum(out[s] != env.answers[t] for s, t in pairs))
            records.append(dict(order=order, shift=shift, failed=failures, triple_hits=hits,
                                readout_conflicts=mismatch, pair_jobs=checks, triple_jobs=lab.tasks,
                                setup_jobs=jobs, setup_calibration=calibration))
    return records


def study():
    costs = []
    for name in ("cycle", "four", "square", "permutations"):
        for i in range(4):
            seed = 29900+i
            rows = [run(name, seed, flag) for flag in (False, True)]
            assert all(x["correct"] for x in rows)
            assert rows[0]["calibration"] == rows[1]["calibration"]
            costs.append(dict(name=name, seed=seed, direct=rows[0]["tasks"], closure=rows[1]["tasks"],
                              calibration=rows[0]["calibration"], pool=rows[0]["audit"]["pool"]))
    return dict(changes=changes(), costs=costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
