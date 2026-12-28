"""Post hoc BABILong audit of D2 against frozen reader answer correctness."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from ..decision_memory.story import assets, state, study
from . import receipt


WIDTH = 8
TASKS = ("qa2", "qa3")
KINDS = ("full_failure", "empty_success", "nonmonotone", "alternatives", "single_set")
OUTPUT = Path(".aris/delivery38/babi.json")


def verify_assets():
    meta = json.loads((assets.HERE / "manifest.json").read_text(encoding="utf-8"))
    metric = "upstream/babilong/metrics.py"
    checks = {assets.ROOT / metric: meta["sha256"][metric]}
    for task in TASKS:
        name = f"babilong/{task}/16k.json"
        checks[assets.DATA / name] = meta["data"][name]
    for path, expected in checks.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local asset checksum mismatch: {path}")


def truth_table(task, row, grade):
    events = list(state.parse(row["input"]))
    fixed, window = events[:-WIDTH], events[-WIDTH:]
    table = []
    for mask in range(1 << len(window)):
        # Selection order never changes story chronology or original offsets.
        selected = [e for i, e in enumerate(window) if mask & (1 << i)]
        guess = state.answer(fixed + selected, row["question"], state.HAND)
        table.append(bool(grade(task, row, guess)))
    return len(events), table


def classify(n, table):
    """Check every subset, including nonmonotone cases with multiple minima."""
    intersection = (1 << n) - 1
    minima = []
    reversal = False
    for mask, success in enumerate(table):
        if success:
            intersection &= mask
            # Strict subsets have smaller masks, even when adjacent deletions all fail.
            if not any(mask & m == m for m in minima):
                minima.append(mask)
            if any(not table[mask | (1 << i)] for i in range(n)):
                reversal = True
    single = bool(minima and intersection) and all(
        success == (mask & intersection == intersection)
        for mask, success in enumerate(table)
    )
    flags = dict(full_failure=not table[-1], empty_success=table[0],
                 nonmonotone=reversal, alternatives=len(minima) > 1, single_set=single)
    kind = next(key for key in KINDS if flags[key])
    return kind, flags


def action_counts(n, table):
    """One b=2 receipt. Compare with independent scans, retaining no row data."""
    calls = positions = 0

    def ask(prefix):
        nonlocal calls, positions
        calls += 1
        positions += len(prefix)
        return table[sum(1 << i for i in prefix)]

    tail = receipt._recover(n, 2, ask)
    counts = {}
    for size in range(min(2, n) + 1):
        acc = Counter(actions=0, first_errors=0, capped_errors=0, top5_fp=0, top5_fn=0)
        for move in permutations(range(n), size):
            order = move + tuple(i for i in range(n) if i not in move)
            first, mask = n + 1, 0
            cap = min(n, 5)
            for length, pos in enumerate(order, 1):
                mask |= 1 << pos
                if table[mask] and first > n:
                    first = length
                if length == cap:
                    top5 = table[mask]
            predicted = receipt.finish(n, tail, move)
            acc.update(actions=1, first_errors=predicted != first,
                       capped_errors=min(predicted, 6) != min(first, 6),
                       top5_fp=predicted <= cap and not top5,
                       top5_fn=predicted > cap and top5)
        counts[str(size)] = acc
    return counts, calls, positions


def add_table(dest, counts):
    dest.update(counts)
    dest.update(questions=1, first_exact=counts["first_errors"] == 0,
                capped_exact=counts["capped_errors"] == 0,
                top5_exact=counts["top5_fp"] + counts["top5_fn"] == 0)


def measure(event_count, table):
    n = min(WIDTH, event_count)
    if len(table) != 1 << n:
        raise ValueError("Incomplete subset table")
    kind, flags = classify(n, table)
    audit = action_counts(n, table) if table[-1] and not table[0] else None
    return event_count, n, kind, flags, audit


def summarize(rows):
    sizes, totals = Counter(), Counter()
    primary = Counter(dict.fromkeys(KINDS, 0))
    flags, all_moves = Counter(), Counter()
    by_kind, by_size = defaultdict(Counter), defaultdict(Counter)
    for event_count, n, kind, applicable, audit in rows:
        totals.update(questions=1, events=event_count, subsets=1 << n)
        sizes[str(n)] += 1
        flags.update(applicable)
        primary[kind] += 1
        if audit is None:
            continue
        measures, calls, positions = audit
        totals.update(d2_calls=calls, d2_positions=positions)
        combined = Counter()
        for size, counts in measures.items():
            add_table(by_size[size], counts)
            combined.update(counts)
        add_table(by_kind[kind], combined)
        add_table(all_moves, combined)
    return dict(totals=totals, window_sizes=sizes, primary=primary, overlapping=flags,
                eligible=all_moves, by_kind=by_kind, by_move_size=by_size)


def run():
    verify_assets()
    grade = study.grader()
    report = {"post_hoc": True, "length": "16k", "max_window": WIDTH, "b": 2, "cap": 5}
    combined = []
    for task in TASKS:
        rows = study.data(task, "16k")
        if len(rows) != 100:
            raise ValueError("Expected 100 questions per task")
        measures = [measure(*truth_table(task, row, grade)) for row in rows]
        report[task] = summarize(measures)
        combined.extend(measures)
    report["pooled"] = summarize(combined)
    return report


if __name__ == "__main__":
    result = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUTPUT)
