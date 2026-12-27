"""Score locked terminal actions without a user simulator or a continuation."""

from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
import json
from math import lcm
from random import Random

from experiments.grounding.sandbox import Sandbox, calls
from experiments.grounding.stream import scan
from .queue import FIXTURE, HERE, LOGS, packed, prepare, split


ARMS = ("original", "replace", "skip", "unrelated")


class CheckedSandbox(Sandbox):
    """Instrument the hash-checked upstream invoke methods without changing their outputs."""

    def __init__(self, fixture):
        super().__init__(fixture / "data", fixture / "tools")
        self.table = {k: self.observe(fn) for k, fn in self.table.items()}

    def observe(self, fn):
        def invoke(**kwargs):
            self.receipts.append(False)
            self.outputs.append(None)
            result = fn(**kwargs)
            self.receipts[-1] = not result.startswith("Error:")
            self.outputs[-1] = result
            return result
        return invoke

    def execute(self, plan):
        self.receipts = []
        self.outputs = []
        return super().execute(plan)


def branch(plan, proposal, arm):
    if arm == "skip":
        return plan[:-1]
    if arm == "original":
        return plan
    name, args = plan[-1]
    changed = deepcopy(args)
    item = proposal["variants"][("replace", "unrelated").index(arm)]
    changed["new_item_ids"][proposal["index"]] = item
    return plan[:-1] + [(name, changed)]


def score(world, tag, prefix, proposal, task):
    seq = list(calls(prefix))
    plan = [(name, args) for _, name, args in seq]
    target = world.execute((a["name"], a["kwargs"]) for a in task["actions"])
    rejected = Counter(reference=world.receipts.count(False))
    outcomes = {}
    for arm in ARMS:
        db = world.execute(branch(plan, proposal, arm))
        outcomes[arm] = int(db == target)
        if arm == "skip":
            rejected["prefix"] = world.receipts.count(False)
            recorded = [prefix[t+1].get("content") for t, n, _ in seq[:-1] if n in world.table]
            mismatches = sum(a != b for a, b in zip(recorded, world.outputs, strict=True))
        else:
            rejected[arm] = int(not world.receipts[-1])
    return dict(tag=tag, text=bool(task["outputs"]), tool=proposal["tool"],
                binding=proposal["binding"], rejected=rejected, prefix_mismatch=mismatches,
                prior_writes=len(recorded), **outcomes)


def unique(row):
    return int(row["replace"] and not (row["original"] or row["skip"] or row["unrelated"]))


def fit(dev):
    raw, credit = Counter(), Counter()
    for row in dev:
        if split(row["tag"][1]) != "dev":
            raise ValueError("test task in training")
        key = row["binding"], row["tool"]
        raw[key] += row["replace"] - row["original"]
        credit[key] += unique(row) - int(row["original"] > row["replace"])
    direct = {k for k in raw if raw[k] > 0}
    reverse = {k for k in credit if credit[k] > 0 and any(
        v < 0 and binding == k[0] and tool != k[1]
        for (binding, tool), v in credit.items())}
    return {"direct": sorted(direct), "reversal": sorted(reverse)}


def compare(rows, treatment, baseline):
    """Equal weight per task. Exact conditional sign flips by integer convolution."""
    diffs = defaultdict(list)
    for row in rows:
        diffs[row["tag"][1]].append(row[treatment] - row[baseline])
    if not diffs:
        return None
    means = [Fraction(sum(v), len(v)) for v in diffs.values()]
    n = len(means)
    scale = lcm(*(m.denominator for m in means))
    counts = Counter({0: 1})
    for m in means:
        if m:
            delta = int(m * scale)
            new = Counter()
            for value, freq in counts.items():
                new[value + delta] += freq
                new[value - delta] += freq
            counts = new
    limit = abs(sum(means) * scale)
    p = sum(c for v, c in counts.items() if abs(v) >= limit) / counts.total()
    rng = Random(17)
    x = list(map(float, means))
    draws = sorted(sum(rng.choices(x, k=n)) / n for _ in range(10_000))
    return dict(fixed=sum(v.count(1) for v in diffs.values()),
                broken=sum(v.count(-1) for v in diffs.values()),
                tasks_up=sum(m > 0 for m in means), tasks_down=sum(m < 0 for m in means),
                mean_delta=float(sum(means) / n), p_flip=p,
                ci95=[draws[249], draws[9749]] if n > 1 else None)


def totals(rows):
    return dict(n=len(rows), tasks=len({r["tag"][1] for r in rows}),
                passed={a: sum(r[a] for r in rows) for a in ARMS},
                unique=sum(map(unique, rows)),
                unique_tasks=sorted({r["tag"][1] for r in rows if unique(r)}),
                also_skip=sum(r["replace"] > r["original"] and r["skip"] for r in rows))


def report(rows, selected, cost):
    def groups(field):
        return {str(k): totals([r for r in rows if r[field] == k])
                for k in sorted({r[field] for r in rows})}

    result = totals(rows)
    clean_ref = [r for r in rows if not r["rejected"]["reference"]]
    result.update(by_text=groups("text"), by_tool=groups("tool"),
                  rejected_reference_tasks=sorted({r["tag"][1] for r in rows
                                                   if r["rejected"]["reference"]}),
                  sensitivity_clean_reference=totals(clean_ref),
                  prior_writes=sum(r["prior_writes"] for r in rows),
                  prior_receipt_text_mismatches=sum(r["prefix_mismatch"] for r in rows),
                  rejects={a: sum(r["rejected"][a] for r in rows)
                           for a in ("reference", "prefix", "original", "replace", "unrelated")},
                  sandbox=cost, db_comparisons=len(rows)*4,
                  visible_history_messages=sum(s["history_messages"] for s in selected),
                  selected_slot_events=sum(s["events"] for s in selected),
                  assistant_hits_control=sum(s["assistant_hits_control"] > 0 for s in selected),
                  max_compact_bytes=max((s["peak_compact_bytes"] for s in selected), default=0),
                  trials=[[*r["tag"], r["tool"], *r["binding"], *(r[a] for a in ARMS)] for r in rows])
    return result


def run(logs=LOGS, fixture=FIXTURE):
    manifest, cohort = prepare(logs, fixture)
    if packed(manifest) != packed(json.loads((HERE / "queue.json").read_bytes())):
        raise ValueError("queue, fixtures or logs changed")
    result = {}
    world = CheckedSandbox(fixture)
    for part in ("dev", "test"):
        start = world.count.copy()
        subset = [c for c in cohort if split(c[0][1]) == part]
        rows = [score(world, *entry) for entry in subset]
        summary = report(rows, [entry[2] for entry in subset], world.count - start)
        # Meter the uncompressed history path separately, never reselect any action.
        summary["max_full_history_zlib_bytes"] = max((scan(e[1])[2] for e in subset), default=0)
        result[part] = summary
        if part == "dev":
            rules = fit(rows)
            summary.update(rules=rules, rules_bytes=len(packed(rules)),
                           training_bytes=len(packed([(r["tool"], r["binding"],
                                                       *(r[a] for a in ARMS)) for r in rows])))
            continue
        for name, accept in rules.items():
            for row in rows:
                apply = (row["binding"], row["tool"]) in accept
                row[name] = row["replace" if apply else "original"]
            summary[name] = dict(passed=sum(r[name] for r in rows),
                                 applied=sum((r["binding"], r["tool"]) in accept for r in rows))
        pairs = [(a, "original") for a in (*ARMS[1:], *rules)]
        pairs += [("replace", "skip"), ("replace", "unrelated"), ("reversal", "direct")]
        summary["paired"] = {f"{a}-{b}": compare(rows, a, b) for a, b in pairs}
        summary["sensitivity_clean_reference"]["replace-skip"] = compare(
            [r for r in rows if not r["rejected"]["reference"]], "replace", "skip")
        strict = [row for row, entry in zip(rows, subset, strict=True)
                  if entry[2]["assistant_hits_control"] == 0]
        summary["sensitivity_no_assistant_hit"] = totals(strict)
        summary["sensitivity_no_assistant_hit"]["replace-skip"] = compare(strict, "replace", "skip")
    return result


if __name__ == "__main__":
    report_data = run()
    (HERE / "result.json").write_text(json.dumps(report_data, sort_keys=True, indent=2) + "\n",
                                     encoding="utf8")
    for section in report_data.values():
        print(json.dumps({k: v for k, v in section.items() if k != "trials"}, indent=2))
