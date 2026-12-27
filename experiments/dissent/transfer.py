"""Exploratory checks, chosen AFTER seeing the first set of results."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .audit import execute
from .bench import ACTIONS, SPLITS, actions, compact, feedback, freeze, load, stream
from .learner import Pool, vote


def pool_data(root):
    rows = load(root, "calibration")
    attempts = actions(root)
    pool = Pool(len(ACTIONS), len(rows))
    for i, row in enumerate(rows):
        pool.start(i, attempts[row["scenario_id"]])
        for event in stream(row):
            pool.event(i, event)
    codes = [sorted(group) for group in pool.groups.values()]
    serialized = pool.snapshot()[0]
    labels = feedback(root, attempts)
    rewards = [labels[r["scenario_id"]] for r in rows]
    for i, hit in enumerate(rewards):
        pool.receive(i, hit)
    program = pool.program()
    blocks = [c for c in codes if c[0] in program]
    return blocks, program, serialized, rewards


def measure(root, out):
    blocks, program, buf, flags = pool_data(root)
    if program != json.loads((out/"program.json").read_bytes()):
        raise ValueError("mismatched discovery")
    cost = {}
    for policy in ("forward", "backward", "contrast"):
        pool = Pool.resume(len(ACTIONS), len(flags), buf)
        opened = execute(pool, flags, policy)
        if pool.program() != program:
            raise ValueError("credit not preserved")
        cost[policy] = len(opened)
    predictions = {}
    for split in SPLITS:
        pred = {}
        for row in load(root, split):
            words = frozenset().union(*stream(row))
            # Calibration-equivalent words may split. Never resolve a partial
            # activation in favour of the observed member without new receipts.
            trusted = [c for c in blocks if all(t in words for t in c)]
            conflict = any(0 < len(words.intersection(c)) < len(c) for c in blocks)
            active = vote(program, trusted)
            pred[row["scenario_id"]] = [active, conflict, bool(trusted)]
        predictions[split] = pred
    digest = freeze(out/"whole.json", predictions)
    original = json.loads((out/"predictions.json").read_bytes())
    result = {}
    for split in SPLITS:
        stats = Counter()
        for label in load(root, split, True):
            sid = label["scenario_id"]
            gold = ACTIONS.index(label["expected_memory_operation"])
            a, conflict, present = predictions[split][sid]
            baseline = original[split][sid]["cells"]
            stats.update(tasks=1, partial=int(conflict), any_whole=int(present),
                         changed=int(a != baseline), nondefault=int(a != 0),
                         correct=int(a == gold), repairs=int(baseline != gold and a == gold),
                         losses=int(baseline == gold and a != gold))
        result[split] = stats
    return dict(exploratory=True, prediction_digest=digest, opened=cost,
                full_blocks=len(blocks), extra_json_bytes=len(compact(blocks)), splits=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    text = json.dumps(measure(args.data, args.out), indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(text, encoding="utf8")
    print(text, end="")
