"""Post-review ambiguity inside the original affine grammar, and local repair."""

from collections import Counter, deque
import json
import random

from .credit import access, locate, predict
from .learn import Probe, learn
from .routing import Unsupported, fit, infer_map, patterns
from .runtime import Program
from .study import Tools, crossed, replay
from .tools import Inbox


class Interior(Inbox):
    def __init__(self, left, right):
        self.left, self.right = left, right
        super().__init__(3)

    def step(self, kind):
        if kind == "reverse":
            v = list(self.q)
            stop = max(self.left, len(v)-self.right)
            self.q = deque(v[:self.left]+v[self.left:stop][::-1]+v[stop:])
        else:
            super().step(kind)


def refine(model, word, play, fringe):
    """Assume one outdated length-preserving private routing rule.

    Generate access strings and reveal each column using the existing probes.
    The learner receives neither the changed command nor the affected lane.
    """
    reset = [next(a for a, row in enumerate(model.live) if set(row) == {x})
             for x in range(len(model.live[0]))]
    witness = locate(model, reset, word, play)
    bad = witness["token"]
    fixed = Program.unpack(model.packet())
    if model.front[bad] is not None:
        raise Unsupported("not a silent routing change")

    def ask(w):
        for x in range(len(reset)):
            if play(w, x):
                return x
        raise Unsupported("missing decision")

    changed = []
    for j, schema in enumerate(model.probes):
        p = Probe(*schema)
        q = len(p.inputs)
        rows = []
        for d in range(2*fringe+3):
            tags = patterns(d, q)
            after = []
            for row in tags:
                lanes = [[] for _ in model.rules]
                lanes[j] = list(row)
                test = access(model, reset, (model.initial, lanes))+(bad,)
                after.append(p.read(ask, test, d))
            if any(len(row) != d for row in after):
                raise Unsupported("changed size")
            origins = infer_map(tags, after, q)
            if any(i < 0 for i, _ in origins):
                raise Unsupported("not pure routing")
            rows.append(origins)
        new = fit(rows)
        if new[2]+new[3] > fringe:
            raise Unsupported("insufficient depth for inferred complexity")
        if json.dumps(new) != json.dumps(model.rules[j][bad]):
            changed.append(j)
            fixed.rules[j][bad] = new
    if len(changed) != 1 or not play(word, predict(fixed, word)[0]):
        raise Unsupported("failed repair check")
    return fixed, dict(**witness, affected=changed, depth=2*fringe+2)


def run():
    output = []
    for left in range(4):
        t = Tools(19, mixed=True)
        t.db = (t.db[0], Interior(left, 3-left))
        try:
            old, _ = learn(t.play, len(t.events), len(t.targets), 4)
            train_cost = t.count
            rng = random.Random(153846)
            for i in range(1, 81):
                word = tuple(crossed(t, 24, rng))
                if not t.play(word, predict(old, word)[0]):
                    break
            else:
                raise AssertionError("no failure found")
            start = t.count
            new, diagnosis = refine(old, word, t.play, 3)
            diagnosis.update(search_jobs=i, cost=t.count-start, initial=train_cost,
                             hit=t.events[diagnosis["token"]] == ("reverse", 1))
            rng = random.Random(44872)
            stats = Counter()
            for d in (4, 5, 17, 103):
                for _ in range(24):
                    w = crossed(t, d, rng)
                    a, _ = replay(old, w, "learned", 512)
                    b, peak = replay(new, w, "learned", 512)
                    s, u = t.play(w, a), t.play(w, b)
                    stats.update(old=s, new=u, jobs=1, gains=int(u > s), losses=int(s > u))
                    stats["peak"] = max(stats["peak"], peak)
            output.append(dict(left=left, right=3-left, diagnosis=diagnosis, heldout=stats))
        finally:
            t.close()
    return output


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
