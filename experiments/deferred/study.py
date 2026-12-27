"""A controlled CSV field task with late requests. Standard library only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random

from .summary import Record, consume, dot
from .synthesis import Trial, fit, predict


K = 5
CAP = (2*(K*(K+1))**2 + K*(K+1) + K + (K*(K+1)).bit_length()+7)//8
WINDOW = CAP*8//3
FRAGMENTS = (',",', ',on,', ',off,', ',invert,', ',note,')


def packet(rng, n):
    # Enforce closed quotes. Only the evaluator knows these token identities.
    row = [rng.randrange(K) for _ in range(n-1)]
    row.append(0 if row.count(0) % 2 else rng.randrange(1, K))
    return row


def targets(row):
    line = "".join(FRAGMENTS[x] for x in row)
    fields, = csv.reader([line], strict=True)
    state = 0
    total = 0
    for token in fields:
        if token == "on":
            state = 1
        if token == "off":
            state = 0
        if token == "invert":
            state ^= 1
            total ^= 1
    return state, total


def window(events, consumed):
    # Exact one-hot materialization of the past WINDOW symbols for the control.
    r = consume(K, events[-WINDOW:])
    return Trial(r, *consumed)


def compress(events, segment=256):
    record = Record(K)
    for j, x in enumerate(events, 1):
        record.append(x)
        if j % segment == 0:
            record = Record.unpack(K, 1, record.pack())
    blob = record.pack()
    return Record.unpack(K, 1, blob), len(blob)


def trace(events, model, q):
    # Executable updates on a new stream, no retained archive required.
    gate, rules = model
    tag = state = 0
    for v in events:
        state = rules[q].step(state, v << (tag*K))
        tag ^= dot(gate or 0, v)
    return state


def evaluate(model, record, q, defaults):
    return defaults[q] if model is None else predict(model, record, q)


def experiment(seed, jobs=128, n=1024, test=32, length=8192):
    rng = Random(seed)
    code = [1 << j for j in range(K)]
    rng.shuffle(code)
    training, windows, sizes = [], [], []
    for _ in range(jobs):
        row = packet(rng, n)
        events = [code[x] for x in row]
        record, size = compress(events)
        sizes.append(size)
        q, a = rng.randrange(2), rng.randrange(2)
        observation = q, a, int(a == targets(row)[q])
        training.append(Trial(record, *observation))
        windows.append(window(events, observation))
    del row, events, record
    defaults = {q: Counter(t.label for t in training if t.request == q).most_common(1)[0][0]
                for q in (0, 1)}
    fake = [t.reward for t in training]
    rng.shuffle(fake)
    shuffled = [Trial(t.record, t.request, t.action, b) for t, b in zip(training, fake)]
    model, stats = fit(training, check=True)
    single, _ = fit(training, gates=False)
    recent, _ = fit(windows)
    scrambled, _ = fit(shuffled)
    null_defaults = {q: Counter(t.label for t in shuffled if t.request == q).most_common(1)[0][0]
                     for q in (0, 1)}
    controls = {"synthesis": model, "one_bit": single, "suffix": recent,
                "shuffle": scrambled}
    separate = {q: fit([t for t in windows if t.request == q])[0] for q in (0, 1)}
    scores = {name: [0, 0, 0] for name in controls}
    scores["suffix_per_request"] = [0, 0, 0]
    scores.update({"known_semantics": [0, 0, 0], "whole_stream": [0, 0, 0]})
    for j in range(test):
        row = packet(rng, length)
        events = [code[x] for x in row]
        old, size = compress(events)
        sizes.append(size)
        tail = consume(K, events[-WINDOW:])
        both = targets(row)
        outcomes = {}
        for name, candidate in controls.items():
            data = tail if name == "suffix" else old
            base = null_defaults if name == "shuffle" else defaults
            outcomes[name] = tuple(evaluate(candidate, data, q, base) for q in range(2))
        outcomes["suffix_per_request"] = tuple(
            evaluate(separate[q], tail, q, defaults) for q in (0, 1))
        # Semantics-aware, streaming reference. It never looks at the parser.
        inside = state = parity = 0
        for token in row:
            if token == 0:
                inside ^= 1
            elif not inside:
                if token in (1, 2):
                    state = int(token == 1)
                elif token == 3:
                    state ^= 1
                    parity ^= 1
        outcomes["known_semantics"] = (state, parity)
        # Re-evaluating the synthesized program on retained raw input, no extra labels.
        outcomes["whole_stream"] = tuple(trace(events, model, q) if model else defaults[q]
                                         for q in range(2))
        assert outcomes["whole_stream"] == outcomes["synthesis"]
        assert outcomes["known_semantics"] == both
        for key, result in outcomes.items():
            scores[key][0] += int(result[0] == both[0])
            scores[key][1] += int(result[1] == both[1])
            scores[key][2] += int(result == both)
    return dict(seed=seed, jobs=jobs, train_length=n, fresh_streams=test, length=length,
                archive_max=max(sizes), archive_total_train=sum(sizes[:jobs]),
                suffix_length=WINDOW, fit={k: v is not None for k, v in controls.items()},
                fallback=defaults, certificates=stats, scores=scores,
                separate_window_fit=[separate[q] is not None for q in range(2)],
                learned=None if not model else dict(gate=model[0],
                    rules=[vars(rule) for rule in model[1].values()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    flags = parser.parse_args()
    report = [experiment(seed) for seed in (27, 28, 29)]
    data = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if flags.save:
        Path(__file__).with_name("results.json").write_text(data, encoding="utf-8")
    print(data, end="")
