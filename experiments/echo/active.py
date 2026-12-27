"""Failure-driven training and component-level scoring on fresh jobs."""

from collections import Counter
import json
import random
from .learn import learn
from .study import Tools, crossed, replay


def run():
    output = []
    for mixed in (False, True):
        for seed in (19, 73, 206):
            t = Tools(seed, mixed)
            try:
                training = random.Random(347+seed)
                jobs = (crossed(t, 32, training) for _ in range(12))
                model, log = learn(t.play, len(t.events), len(t.targets), 4, jobs=jobs)
                assert (t.count, t.steps) == (log["trials"], log["steps"])
                log.update(program_bytes=len(model.packet()), seed=seed, mixed=mixed,
                           sizes=[len(p[2]) for p in model.probes])
                # Score in the evaluator only. No individual labels during learning.
                held = random.Random(20917+seed)
                results = Counter()
                for _ in range(24):
                    word = crossed(t, 96, held)
                    old, _ = replay(model, word, "newest", 512)
                    new, size = replay(model, word, "learned", 512)
                    if old is None or new is None:
                        raise AssertionError("overflow")
                    s = t.play(word, old)
                    u = t.play(word, new)
                    truth = [db.read() for db in t.db]
                    results.update(jobs=1, old=s, new=u, gains=int(u > s), losses=int(s > u))
                    results["peak"] = max(size, results["peak"])
                    for a, b, x in zip(t.targets[old], t.targets[new], truth, strict=True):
                        results.update(parts=1, old_hit=int(a == x), new_hit=int(b == x),
                                       repaired=int(a != x == b), damaged=int(a == x != b))
                output.append(dict(training=log, test=results))
            finally:
                t.close()
    return output


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
