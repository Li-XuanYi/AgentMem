"""Post hoc audit of D2 using fixed CATCH readers. See CATCH_CHECK.md."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import json
from pathlib import Path

from ..credit_tests import catch_reader as native, readout_audit as fresh
from ..credit_tests.catch_run import runner
from ..credit_tests.catch_run.metrics import assess
from .receipt import _recover, finish


def selected(items, mask):
    return [x for i, x in enumerate(items) if mask & (1 << i)]


def native_hits(texts, probe):
    """Select possible votes and vetoes for *any* value, including tied ones."""
    legend = json.loads(probe["state_legend"])
    forms = {k: [native._terms(v) for v in values.values()] for k, values in legend.items()}
    common = {k: set.intersection(*map(set, vs)) for k, vs in forms.items()}
    topic = set.intersection(*common.values()) & set(native._terms(probe["question"]))
    subjects = {k: words - topic or words for k, words in common.items()}
    vocabulary = set.union(*common.values())
    rules, bodies, actions = [], [], []
    for i, text in enumerate(texts):
        if native._ARROW.search(text):
            rows, lines = native._table(text, probe["action_choices"], legend)
            if rows:
                rules.append(i)
                actions.extend(a for choices in rows.values() for a in choices)
        else:
            lines = text.casefold().splitlines()
        bodies.append(lines)

    def supports(words, seen):
        # Same eligibility as _infer, before authority, veto and tie resolution.
        for k, variants in forms.items():
            if not subjects[k] <= seen:
                continue
            for phrase in variants:
                specific = set(phrase) - common[k]
                if phrase and specific <= seen and (
                    (specific and subjects[k]) or any(words[j:j+len(phrase)] == phrase
                                                     for j in range(len(words)))):
                    return True
        return False

    sources = [i for i, lines in enumerate(bodies) if native._aliases(lines, vocabulary)]
    hits = set(sources) | set(rules)
    # At most two alias-bearing events in this release. An alias can disappear
    # under deletion, so check the empty and partial dictionaries too.
    for mask in range(1 << len(sources)):
        aliases = native._aliases([s for i in selected(sources, mask) for s in bodies[i]], vocabulary)
        anchors = set.union(*subjects.values())
        anchors.update(a[0] for a in aliases)
        anchors.update(s.split()[0] for s, k in native._WORDS.items() if k in anchors)
        if not all(subjects.values()):
            anchors.clear()
        for i, lines in enumerate(bodies):
            if i not in hits and any(supports(words, seen)
                                     for _, _, words, seen in native._claims(lines, aliases, anchors)):
                hits.add(i)
    return rules, sorted(hits), actions


def fresh_hits(texts, probe):
    rules, hits, actions = [], [], []
    for i, text in enumerate(texts):
        rows = [a for _, a in fresh.ROW.findall(text) if a in probe["action_choices"]]
        if rows:
            rules.append(i)
            actions.extend(rows)
        if rows or fresh.LEX.search(text) or fresh.CLAIM.search(text):
            hits.append(i)
    return rules, hits, actions


def predict(job):
    split, texts, probe = job
    finder = fresh_hits if split == "fresh" else native_hits
    rules, hits, actions = finder(texts, probe)
    if len(rules) != 1:
        raise ValueError("expected one rule event")
    variable = sorted(rules + [i for i in hits if i not in rules][:7])
    fixed = sorted(set(hits) - set(variable))

    def read(indices):
        text = "\n".join(texts[i] for i in indices)
        if split == "fresh":
            return fresh.answer(text, probe)
        return {"status": "ok", "output": native.answer(text, probe)}

    masks = range(1 << len(variable))
    predictions = [read(sorted(fixed + selected(variable, mask))) for mask in masks]
    removed = [read(selected(variable, mask)) for mask in masks] if fixed else []
    return actions, len(fixed), predictions, removed, read(range(len(texts)))


def classify(bits):
    """Examine the entire success family, even when the full input fails."""
    full = len(bits) - 1
    successes = [m for m, hit in enumerate(bits) if hit]
    core, minima, reversals = full, [], 0
    for m in successes:
        core &= m
        if not any(m & a == a for a in minima):
            minima.append(m)
        reversals += sum(not bits[m | (1 << i)] for i in range(full.bit_length()))
    exact = bool(successes and core and bits[core]) and all(
        hit == (m & core == core) for m, hit in enumerate(bits))
    if not bits[full]:
        category = "full_failed"
    elif bits[0]:
        category = "empty_succeeded"
    elif reversals:
        category = "nonmonotone"
    elif exact:
        category = "single_required_set"
    else:
        category = "alternatives"
    return category, len(minima), reversals, core.bit_count() if exact else None


def check_table(bits):
    n = (len(bits) - 1).bit_length()
    calls = errors = entries = 0

    def ask(prefix):
        nonlocal calls
        calls += 1
        return bits[sum(1 << i for i in prefix)]

    tail = _recover(n, 2, ask)
    for size in range(3):
        for move in permutations(range(n), size):
            order = list(move) + [i for i in range(n) if i not in move]
            mask = 0
            for length in range(n + 1):
                if bits[mask]:
                    break
                if length < n:
                    mask |= 1 << order[length]
            else:
                length = n + 1
            errors += finish(n, tail, move) != length
            entries += 1
    return calls, entries, errors


def summarize(results, probes, refs, remove=False):
    counts, hist = Counter(), {name: Counter() for name in (
        "window_size", "fixed_count", "table_rows", "rows_for_target", "distinct_actions")}
    summary = {k: {name: Counter() for name in (
        "counts", "category", "minima", "required_size", "d2_failures_by_category")}
        for k in ("action", "success")}
    for key, (rows, fixed, predictions, removed, raw) in results.items():
        if remove and not fixed:
            continue
        if remove:
            predictions = removed
        ref = refs[key]
        scores = [assess(probes[key], ref, p) for p in predictions]
        acts = {p["output"]["action"] for p in predictions if p["output"]["decision"] == "act"}
        hist["window_size"][(len(scores)-1).bit_length()] += 1
        hist["fixed_count"][fixed] += 1
        hist["table_rows"][len(rows)] += 1
        hist["rows_for_target"][rows.count(ref["expected_action"])] += 1
        hist["distinct_actions"][len(acts)] += 1
        counts.update(variants=1, subsets=len(scores), full_output_changed=predictions[-1] != raw,
                      abstained=sum(s["abstain"] for s in scores), full_abstained=scores[-1]["abstain"],
                      invalid=sum(not s["valid"] for s in scores),
                      differing_bits=sum(s["action"] != s["success"] for s in scores))
        for outcome, group in summary.items():
            bits = [s[outcome] for s in scores]
            category, minima, edges, size = classify(bits)
            calls, entries, errors = check_table(bits)
            group["category"][category] += 1
            group["minima"][minima] += 1
            if size:
                group["required_size"][size] += 1
            if errors:
                group["d2_failures_by_category"][category] += 1
            group["counts"].update(
                successful_subsets=sum(bits), any_success=any(bits), full_success=bits[-1],
                multiple_minima=minima > 1, reversal_cases=edges > 0, reversal_edges=edges,
                d2_calls=calls, entries=entries, wrong_entries=errors, exact_tables=errors == 0,
                wrong_tables=errors > 0, exact_with_success=not errors and any(bits))
    return dict(counts=counts, hist=hist, **summary)


def audit(split, pool):
    import pyarrow.parquet as pq

    seals = json.loads((runner.HERE / "seals.json").read_text(encoding="utf8"))
    for kind, stage in (("probes", "predict"), ("trajectories", "commit"), ("scoring", None)):
        path = runner.DATA / kind / f"{split}.parquet"
        expected = seals[stage]["manifest"]["files"] if stage else seals["score_inputs"]
        if runner.digest(path) != expected[path.as_posix()]:
            raise ValueError(f"changed data: {path}")
    probes = {k: {p: row[p] for p in runner.PUBLIC}
              for k, row in runner.parquet("probes", split).items()}
    streams = runner.parquet("trajectories", split)
    jobs = ((split, [e["content"] for e in runner.public_events(streams[k])], probes[k])
            for k in probes)
    results = dict(zip(probes, pool.map(predict, jobs), strict=True))
    refs = runner.keyed(pq.read_table(runner.DATA / "scoring" / f"{split}.parquet",
                                      columns=["case_id", "expected_action", "expected_state"]).to_pylist())
    if refs.keys() != results.keys():
        raise ValueError("mismatched scoring keys")
    return dict(main=summarize(results, probes, refs),
                overflow_removed=summarize(results, probes, refs, remove=True))


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        report = {split: audit(split, pool) for split in runner.SPLITS}
    path = Path(".aris/delivery38/catch.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    for split, result in report.items():
        print(split, result["main"])


if __name__ == "__main__":
    main()
