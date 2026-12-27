"""Freeze MemPatch memory-operation predictions, then evaluate in a separate pass."""

import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path
from random import Random

from .bench import ACTIONS, SPLITS, actions, compact, feedback, freeze, load, stream
from .learner import Cell, Pool, bits, vote

K = len(ACTIONS)


def fit(rows, choices, y):
    """A batch of interleaved tasks. Centred on the worst delay before credit."""
    pool = Pool(K, len(rows))
    events = []
    for i, r in enumerate(rows):
        pool.start(i, choices[r["scenario_id"]])
        events.append(stream(r))
    sizes = []
    splits = merges = 0
    for frame in zip_longest(*events):
        for i, words in enumerate(frame):
            if words is not None:
                pool.event(i, words)
        buf, flat = pool.snapshot()
        sizes.append([len(pool.groups), len(buf), flat])
        splits += pool.splits
        merges += pool.merges
        pool = Pool.resume(K, len(rows), buf)
    total = len({w for group in pool.groups.values() for w in group})
    for i in reversed(range(len(rows))):
        pool.receive(i, y[rows[i]["scenario_id"]])
    program = pool.program()
    return program, dict(vocabulary=total, settled_groups=len(pool.groups),
                         splits=splits, merges=merges+pool.merges, checkpoints=sizes,
                         voter_terms=len(program), voter_json_bytes=len(compact(program)))


def flat_train(rows, choices, y, freeze_after=None):
    """Per-word elimination. Optional irreversible early aliasing."""
    seen = [frozenset().union(*stream(row)) for row in rows]
    initial = Cell((1 << K)-1)
    states = defaultdict(lambda: initial)
    alias = {}
    for word in frozenset().union(*seen):
        alias[word] = (word if freeze_after is None else
                       tuple(word in ws for ws in seen[:freeze_after]))
    for i, words in enumerate(seen):
        sid = rows[i]["scenario_id"]
        for key in {alias[t] for t in words}:
            states[key] = states[key].observe(0).settle(0, choices[sid], y[sid])
    return {w: next(bits(states[key].possible)) for w, key in alias.items()
            if states[key].possible.bit_count() == 1}


def label_shuffle(choices, outcomes):
    rng = Random(33)
    result = dict(outcomes)
    for a in range(K):
        keys = [k for k in choices if choices[k] == a]
        vals = [outcomes[k] for k in keys]
        rng.shuffle(vals)
        result.update(zip(keys, vals))
    return result


def nearest(archive, words):
    if not archive:
        return 0
    return max(archive, key=lambda x: len(x[0] & words)/max(1, len(x[0] | words)))[1]


def predict(root, out):
    out.mkdir(parents=True, exist_ok=True)
    attempt_path = out/"attempts.json"
    attempts = freeze(attempt_path, actions(root))
    chosen = json.loads(attempt_path.read_bytes())
    flags = feedback(root, chosen)
    rows = load(root, "calibration")
    programs = {}
    programs["cells"], train = fit(rows, chosen, flags)
    programs["flat"] = flat_train(rows, chosen, flags)
    programs["locked"] = flat_train(rows, chosen, flags, freeze_after=32)
    if programs["flat"] != programs["cells"]:
        raise AssertionError("exactness of pooling failed")
    programs["shuffle"], _ = fit(rows, chosen, label_shuffle(chosen, flags))
    archive = [(frozenset().union(*stream(r)), chosen[r["scenario_id"]]) for r in rows
               if flags[r["scenario_id"]]]
    train.update(attempts=attempts, correct_attempts=sum(flags.values()),
                 success_archive_bytes=len(compact([[sorted(s), a] for s, a in archive])),
                 program_digest=freeze(out/"program.json", programs["cells"]))
    pred = {}
    for split in SPLITS:
        cases = {}
        for row in load(root, split):
            events = tuple(stream(row))
            ws = frozenset().union(*events)
            result = {name: vote(program, events) for name, program in programs.items()}
            result.update(default=0, last=vote(programs["cells"], events[-1:]),
                          nearest=nearest(archive, ws))
            cases[row["scenario_id"]] = result
        pred[split] = cases
    return dict(training=train, predictions=freeze(out/"predictions.json", pred))


def score(root, out):
    predictions = json.loads((out/"predictions.json").read_bytes())
    scores = {}
    for split in SPLITS:
        cases = predictions[split]
        labels = load(root, split, scoring=True)
        if len(cases) != len(labels) or set(cases) != {x["scenario_id"] for x in labels}:
            raise ValueError("unaligned answers")
        gold = {r["scenario_id"]: ACTIONS.index(r["expected_memory_operation"]) for r in labels}
        counts = {}
        for name in next(iter(cases.values())):
            gains = losses = correct = 0
            for sid, pred in cases.items():
                ok = pred[name] == gold[sid]
                new = pred["cells"] == gold[sid]
                correct += ok
                gains += new and not ok
                losses += ok and not new
            counts[name] = dict(correct=correct, repairs=gains, losses=losses)
        per_action = Counter(ACTIONS[a] for a in gold.values())
        hits = Counter(ACTIONS[a] for sid, a in gold.items() if cases[sid]["cells"] == a)
        scores[split] = dict(tasks=len(cases), policies=counts, truth=per_action, hits=hits)
    return scores


def run(root, out):
    result = predict(root, out)
    result["scores"] = score(root, out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("predict", "score", "both"), default="both")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save and args.mode != "both":
        parser.error("saving the complete report requires both stages")
    fn = {"predict": predict, "score": score, "both": run}[args.mode]
    body = json.dumps(fn(args.data, args.out), indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_name("results.json").write_text(body, encoding="utf8")
    print(body, end="")
