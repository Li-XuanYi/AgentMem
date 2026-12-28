"""Aggregate scoring and offline diagnostics for frozen single-swap proposals."""
from math import isfinite

import numpy as np

from experiments.decision_memory.retrieval import benchmark
from experiments.delivery_credit import score
from experiments.fragment_index import score as previous


PERCENTAGES = (5, 10, 20, 50, 100)


def _validate(packets, entries, controls):
    if (not isinstance(packets, (list, tuple)) or not packets
            or any(not isinstance(p, dict) or not isinstance(p.get("docs"), list)
                   or not isinstance(p.get("queries"), list) for p in packets)):
        raise ValueError("Expected packets with documents and queries")
    if (not isinstance(entries, (list, tuple)) or not entries
            or len(entries) != sum(len(p["queries"]) for p in packets)):
        raise ValueError("Expected one prediction per input question, in order")
    methods = None
    sizes = (len(p["docs"]) for p in packets for _ in p["queries"])
    for entry, size in zip(entries, sizes, strict=True):
        if not isinstance(entry, dict) or set(entry) != {"ids", "scores"}:
            raise ValueError("Expected ids and scores")
        ids, scores = entry["ids"], entry["scores"]
        if (not isinstance(ids, list) or len(ids) != 12
                or any(type(i) is not int or not 0 <= i < size for i in ids)
                or len(set(ids)) != 12):
            raise ValueError("Expected twelve distinct valid original positions")
        if (not isinstance(scores, dict) or not scores or "cross" in scores
                or any(not isinstance(m, str) or not m for m in scores)):
            raise ValueError("Invalid method names or reserved name cross")
        if methods is None:
            methods = set(scores)
        if set(scores) != methods:
            raise ValueError("Inconsistent method sets")
        for matrix in scores.values():
            if (not isinstance(matrix, list) or len(matrix) != 2
                    or any(not isinstance(row, list) or len(row) != 7
                           or any(type(x) is not float or not isfinite(x) for x in row)
                           for row in matrix)):
                raise ValueError("Expected a 2 by 7 matrix of finite floats")
    if not isinstance(controls, dict) or not controls:
        raise ValueError("Specify at least one branch")
    for branch, names in controls.items():
        if (branch not in methods or not isinstance(names, (list, tuple))
                or any(not isinstance(m, str) or m not in methods or m == branch for m in names)
                or len(set(names)) != len(names)):
            raise ValueError("Invalid branch or mechanism controls")
    return sorted(methods)


def _outcomes(row, ids, native):
    """Action 0 keeps cross. Actions 1..7 replace rank 4, 8..14 replace rank 5."""
    outcomes = [score._score(row, ids[:5], native)]
    for slot in (3, 4):
        for incoming in ids[5:]:
            order = ids[:5]
            order[slot] = incoming
            outcomes.append(score._score(row, order, native))
    return outcomes


def _changes(before, after, selected):
    return dict(selected=int(selected), gain=int((after > before).sum()),
                loss=int((after < before).sum()))


def _summary(methods, values, actions):
    result = score._summary(values, methods)
    for j, item in enumerate(result.values()):
        item.update(_changes(values[:, 0, 1], values[:, j, 1], np.count_nonzero(actions[:, j])))
    return result


def _cohort(report, key, rows, outcomes, methods, actions):
    # The leading method is always cross. Retain the author's metrics for every action.
    actions = np.column_stack((np.zeros(len(rows), dtype=int), actions))
    values = outcomes[np.arange(len(rows))[:, None], actions]
    names = ["cross", *methods]
    report[key] = _summary(names, values, actions)
    multi = np.array([len(r.gold) > 1 for r in rows])
    report["subsets"][key] = dict(multi=_summary(names, values[multi], actions[multi]))
    before, legal = outcomes[:, 0, 1], outcomes[:, 1:, 1]
    report["audit"][key] = dict(n=len(rows),
                                repairable=int((legal.max(axis=1) > before).sum()),
                                damageable=int((legal.min(axis=1) < before).sum()))
    return {name: values[:, j, 1] for j, name in enumerate(names)}


def _pairs(hits, branch, groups):
    return {m: benchmark.paired(hits[branch], values, groups)
            for m, values in hits.items() if m != branch}


def _counts(before, after, selected):
    return dict(n=len(after), correct=int(after.sum()), all=float(after.mean()) if len(after) else None,
                **_changes(before, after, selected))


def _forced(offsets, methods, hits, best, confidence):
    """Offline only. Each method ranks the scored questions independently."""
    n = len(hits)
    result = {str(p): {} for p in PERCENTAGES}
    before = hits[:, 0]
    for j, m in enumerate(methods):
        order = np.lexsort((offsets, -confidence[:, j]))
        after = before.copy()
        for p in PERCENTAGES:
            count = n * p // 100
            selected = order[:count]
            after[selected] = hits[selected, best[selected, j]]
            result[str(p)][m] = _counts(before, after, count)
    return result


def _same_incoming(branch, methods, scores, hits, best, actions, groups):
    """Fix the branch's incoming choice. Everyone must evict one of ranks 4 and 5."""
    j = methods.index(branch)
    rows = np.arange(len(hits))
    columns = (best[:, j] - 1) % 7
    slots = scores[rows, :, :, columns].argmax(axis=2)
    choices = 1 + columns[:, None] + 7 * slots
    after = hits[rows[:, None], choices]
    oracle = np.maximum(hits[rows, 1 + columns], hits[rows, 8 + columns])
    result = {}
    for key, mask in (("selected", actions[:, j] > 0), ("all", np.ones(len(rows), dtype=bool))):
        n = int(mask.sum())
        observed = {m: after[mask, k] for k, m in enumerate(methods)}
        result[key] = dict(n=n, oracle_correct=int(oracle[mask].sum()),
                           methods={m: _counts(hits[mask, 0], values, n)
                                    for m, values in observed.items()},
                           pairs=_pairs(observed, branch, groups[mask]) if n else {})
    return result


def evaluate(split, packets, entries, controls):
    """Score frozen predictions. Only main-cohort questions enter paired and forced comparisons."""
    if split not in ("lme", "beam"):
        raise ValueError("Expected 'lme' or 'beam'")
    methods = _validate(packets, entries, controls)
    rows, native = score._lme(packets) if split == "lme" else score._beam(packets)
    scores = np.array([[entries[r.offset]["scores"][m] for m in methods] for r in rows])
    flat = scores.reshape(len(rows), len(methods), 14)
    best = flat.argmax(axis=2) + 1  # first maximum in row-major order
    confidence = flat.max(axis=2)
    actions = np.where(confidence > 0, best, 0)
    outcomes = np.array([_outcomes(r, entries[r.offset]["ids"], native) for r in rows])

    test = [r for r in rows if r.test]
    mask = np.array([r.test for r in rows])
    groups = benchmark.clusters(test) if split == "lme" else np.array([r.packet for r in test])
    report = dict(split=split, questions=len(entries), clusters=len(set(groups)),
                  native_evaluations=len(rows) * 15 if native else 0, audit={}, subsets={})
    hits = _cohort(report, "test", test, outcomes[mask], methods, actions[mask])
    report["pairs"] = pairs = {m: _pairs(hits, m, groups) for m in controls}
    if split == "lme":
        _cohort(report, "official", rows, outcomes, methods, actions)
        primary = {m: pairs[m]["cross"].copy() for m in controls}
        mechanism = {m: {b: pairs[m][b].copy() for b in controls[m]} for m in controls}
        previous._holm(primary.values())
        previous._holm(pair for branch in mechanism.values() for pair in branch.values())
        report.update(primary=primary, mechanism=mechanism,
                      evaluator_sha256=previous.EVALUATOR_SHA256, runner_sha256=score.RUNNER_SHA256,
                      source_sha256=score.data.HASH[score.data.TARGET])
    else:
        report["references"] = "local_export" if score.BEAM_REFS.is_file() else "parquet"

    legal_hits = outcomes[mask, :, 1]
    report["forced"] = _forced([r.offset for r in test], methods, legal_hits, best[mask], confidence[mask])
    report["same_incoming"] = {
        m: _same_incoming(m, methods, scores[mask], legal_hits, best[mask], actions[mask], groups)
        for m in controls
    }
    return report
