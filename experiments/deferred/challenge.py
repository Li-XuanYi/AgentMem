"""Post-study falsification. No oracle is used to propose a disagreement."""

import argparse
import json
from pathlib import Path
from random import Random

from .study import K, compress, packet, targets
from .synthesis import Trial, fit, predict, invent_tests


def audit(trials, record, q):
    """Can either answer still be explained by some fully consistent program?"""
    solutions, rejected = {}, {}
    for label in (0, 1):
        hypothesis = Trial(record, q, label, 1)
        model, stats = fit([*trials, hypothesis], check=True)
        if model is None:
            rejected[label] = stats
        else:
            assert predict(model, record, q) == label
            assert all(predict(model, t.record, t.request) == t.label for t in trials)
            solutions[label] = model
    return solutions, rejected


def controllers(solutions):
    return {out: [h, *[vars(rule) for rule in rules.values()]]
            for out, (h, rules) in solutions.items()}


def test_new_length(seed=29):
    rng = Random(seed)
    code = [1 << j for j in range(K)]
    rng.shuffle(code)
    data = []
    for _ in range(128):
        row = packet(rng, 1024)
        rec, _ = compress([code[x] for x in row])
        q, a = rng.randrange(2), rng.randrange(2)
        data.append(Trial(rec, q, a, int(a == targets(row)[q])))
    # Independent evaluator knows the closed-row grammar. The learner sees
    # only records, request and action/outcome for completed trials.
    first, _ = fit(data)
    # New active branch from the same old statistics. The proposal only sees
    # anonymous letters. Run it if and only if the evaluator accepts the syntax.
    tests = invent_tests(data, first)
    _, word, query, rival = tests[0]
    probe = compress([1 << symbol for symbol in word])[0]
    a = predict(first, probe, query)
    assert a != predict(rival, probe, query)
    raw_test = [code.index(1 << symbol) for symbol in word]
    assert raw_test.count(0) % 2 == 0
    result = int(a == targets(raw_test)[query])
    active_data = data + [Trial(probe, query, a, result)]
    active, _ = fit(active_data, check=True)
    q = 1
    rows = [packet(rng, 8193) for _ in range(16)]
    records = [compress([code[x] for x in row])[0] for row in rows]
    both, _ = audit(data, records[0], q)
    answer = predict(first, records[0], q)
    # Only now request the single actual bit. No retry on any previous record.
    r = int(answer == targets(rows[0])[q])
    data.append(Trial(records[0], q, answer, r))
    revised, _ = fit(data, check=True)
    choices, excluded = audit(data, records[1], q)
    results = []
    for model in (first, revised):
        results.append(sum(predict(model, rec, q) == targets(row)[q]
                           for rec, row in zip(records[1:], rows[1:])))
    generated = dict(test_count=len(tests), word=word, request=query,
                     action=a, feedback=result, open_after=len(invent_tests(active_data, active)),
                     correct=sum(predict(active, rec, q) == targets(row)[q]
                                 for rec, row in zip(records, rows)))
    return dict(active=generated, seed=seed, length=8193, request=q,
                before=controllers(both), reward=r, after=controllers(choices),
                rejected=excluded, evaluation_count=len(records)-1,
                correct_on_remaining=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    flags = parser.parse_args()
    data = json.dumps(test_new_length(), indent=2, allow_nan=False)+"\n"
    if flags.save:
        Path(__file__).with_suffix(".json").write_text(data, encoding="utf-8")
    print(data, end="")
