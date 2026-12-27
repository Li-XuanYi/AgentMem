"""Adverse length and post-installation merge checks, after observing even lengths."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from .compiler import Machine, apply, known
from .design import bit, signature
from .release import mismatch, request
from .study import absorb, credit, matched, plan, task


def directed(rng, n):
    w = [rng.randrange(3) for _ in range(n-3)]
    to_add = [i for i in range(3) if w.count(i) % 2 == 0]
    return w + to_add + [0]*(3-len(to_add))


def study(seeds=48):
    lengths = {group: Counter() for group in ("even", "odd", "all_odd")}
    merges = Counter()
    for seed in range(seeds):
        law = Random(4000+seed).getrandbits(27)
        eq = matched(3, 3, law, plan(3, 3, 4, 96), seed)
        m = Machine(3, 3, eq)
        evaluator = known(3, 3, law)
        transfer = m.migration_to(evaluator)
        rng = Random(5000+seed)
        rows = ([rng.randrange(3) for _ in range(2048)],
                [rng.randrange(3) for _ in range(2049)], directed(rng, 2049))
        for (name, stats), word in zip(lengths.items(), rows):
            state = m.run(word)
            value = m.answer(state)
            correct = evaluator.answer(evaluator.run(word))
            forced = bit(eq.solution(), signature(3, 3, word)[-1])
            assert (value is None) == all(word.count(i) % 2 for i in range(3))
            stats.update(certified=int(value is not None), zero_fill_correct=int(forced == correct))
        # The first uncertain pair with respect to a fixed reference state is
        # selected by the learner, before examining the true posterior point.
        left = m.initial
        for right in sorted(m.reachable()):
            status, measurements, decision = request(m, eq, left, right, 8)
            if status == "measure":
                break
        else:
            merges.update(no_pair=1)
            continue
        assert request(m, eq, left, right, 7)[0] == "insufficient"
        obs = [task(3, 3, law, t, rng) for t in measurements]
        falsifier = mismatch(decision, [credit(x) for x in obs])
        l, r = apply(transfer, left), apply(transfer, right)
        if falsifier is not None:
            assert evaluator.answer(evaluator.run(falsifier, l)) != evaluator.answer(
                evaluator.run(falsifier, r))
        else:
            assert l == r
        for test, transcript in zip(measurements, obs):
            absorb(eq, 3, 3, test, transcript)
        new = Machine(3, 3, eq)
        migration = m.migration_to(new)
        assert (apply(migration, left) == apply(migration, right)) == (falsifier is None)
        merges.update(selected=1, refused_at_seven=1, test_jobs=len(measurements),
                      decisions=sum(map(len, obs)), safe=int(falsifier is None),
                      counterexample=int(falsifier is not None),
                      max_suffix_per_case_sum=max(len(w) for _, _, w in decision))
    return dict(seeds=seeds, lengths=lengths, merges=merges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    result = json.dumps(study(), indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(result, encoding="utf-8")
    print(result, end="")
