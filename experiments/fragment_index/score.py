"""Offline, label-aware scoring of frozen LongMemEval-S rankings. See SCORE.md."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np

from experiments.decision_memory.retrieval import benchmark


EVALUATOR = Path(__file__).resolve().parents[2] / ".aris/lme-prep/longmem_eval.py"
EVALUATOR_SHA256 = "c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349"
CONTROLS = {
    "w1": ("w1_uniform", "w1_matched", "cluster", "half"),
    "w3": ("w3_count", "w3_relevance", "w3_fixed", "half"),
}
REQUIRED = frozenset({
    "w1", "w1_uniform", "w1_semantic", "w1_lexical", "w1_matched", "w1_shuffle",
    "w3", "w3_once", "w3_relevance", "w3_count", "w3_positive", "w3_shuffle", "w3_fixed",
    "minilm", "bm25", "half", "cluster", "mean", "first_last", "farthest", "rrf",
    "full_max", "full_mix", "exact_lexical", "mean_float",
    "bloom", "peak", "no_lexical", "no_local", "w1_cut_only", "w1_weight_only", "rrf_original",
})


def _validate(predictions, raw):
    ids = {item["question_id"] for item in raw}
    if len(raw) != 500 or len(ids) != len(raw):
        raise ValueError("Expected 500 unique LongMemEval-S questions")
    if not isinstance(predictions, Mapping) or set(predictions) != ids:
        raise ValueError("Predictions must cover exactly the 500 question IDs")
    methods = None
    for item in raw:
        qid = item["question_id"]
        ranks = predictions[qid]
        if not isinstance(ranks, Mapping) or not REQUIRED.issubset(ranks):
            raise ValueError(f"Missing required rankings for {qid}")
        if methods is None:
            methods = set(ranks)
        if set(ranks) != methods:
            raise ValueError(f"Inconsistent method set for {qid}")
        size = len(item["haystack_sessions"])
        if size != len(item["haystack_session_ids"]) or size != len(item["haystack_dates"]):
            raise ValueError(f"Misaligned session fields for {qid}")
        for name, order in ranks.items():
            if (not isinstance(order, (list, tuple)) or len(order) != 5
                    or any(isinstance(i, bool) or not isinstance(i, Integral)
                           or not 0 <= i < size for i in order)
                    or len(set(order)) != 5):
                raise ValueError(f"Invalid top five positions for {qid}/{name}")
    return sorted(methods)


def _cohorts(raw):
    _, test, audit = benchmark.split(raw)
    # Rebuild the official cohort before the old development collision filter.
    official, expected_test = [], []
    for i, item in enumerate(sorted(raw, key=lambda x: x["question_id"])):
        if "_abs" in item["question_id"]:
            continue
        row = benchmark.example(item)
        if row.evidence:
            official.append(row)
            if i % 5:
                expected_test.append(row.qid)
    if (len(official) != 419 or [row.qid for row in test] != expected_test
            or audit["exclusions_and_raw"] != {
                "dev_raw": 100, "dev_abs": 6, "dev_no_user_evidence": 9,
                "dev_excluded_session_collision": 57,
                "test_raw": 400, "test_abs": 24, "test_no_user_evidence": 42,
            }
            or audit["test"] != {
                "n": 334, "sessions": 15875, "over_five": 2,
                "evidence_histogram": {1: 107, 2: 184, 3: 26, 4: 12, 5: 3, 6: 2},
            }):
        raise ValueError("Unexpected LongMemEval-S split or evidence counts")
    groups = benchmark.clusters(test)
    if len(np.unique(groups)) != 328:
        raise ValueError("Unexpected primary evidence clusters")
    return test, official, audit, groups


def _cluster_diagnostic(groups):
    sizes = np.bincount(groups)
    # Even unanimous nonzero cluster changes have two equally extreme signs.
    return {"clusters": len(sizes), "largest": int(sizes.max()),
            "two_sided_p_lower_bound": 2.0 ** (1 - len(sizes))}


def _holm(comparisons):
    """Update a single prespecified family, preserving the unadjusted p values."""
    ordered = sorted(comparisons, key=lambda pair: pair["p"])
    adjusted = 0.0
    for index, pair in enumerate(ordered):
        adjusted = min(1.0, max(adjusted, (len(ordered) - index) * pair["p"]))
        pair["holm_p"] = adjusted


def _comparisons(test, scores, methods, groups):
    values = {m: [scores[row.qid][m][1] for row in test] for m in methods}
    pairs = {m: {base: benchmark.paired(values[m], values[base], groups)
                 for base in methods if base != m} for m in CONTROLS}
    primary = {m: pairs[m]["minilm"] for m in CONTROLS}
    mechanism = {m: {base: pairs[m][base] for base in controls}
                 for m, controls in CONTROLS.items()}
    _holm(primary.values())
    _holm(pair for branch in mechanism.values() for pair in branch.values())
    return {"pairs": pairs, "primary": primary, "mechanism": mechanism}


def evaluate(predictions, raw):
    """Score all methods on frozen ranks. The caller checks the raw file SHA-256."""
    methods = _validate(predictions, raw)
    test, official, audit, groups = _cohorts(raw)
    if benchmark.digest(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError("Unexpected LongMemEval author evaluator SHA-256")
    # The historical runner imports scikit-learn, only needed when scoring.
    from experiments.decision_memory.retrieval.run import evaluator, summarize

    native = evaluator(EVALUATOR)
    scores = {}
    for row in official:
        scores[row.qid] = {}
        for name, order in predictions[row.qid].items():
            result = native(order, sorted(row.evidence), row.ids, k=5)
            if not np.allclose(result, benchmark.metrics(order, row), rtol=0, atol=1e-12):
                raise AssertionError(f"Author metric mismatch for {row.qid}/{name}")
            scores[row.qid][name] = list(map(float, result))

    all_sessions = [replace(row, evidence=set(row.ids)) for row in test]
    report = {
        "split": audit,
        "evaluator_sha256": EVALUATOR_SHA256,
        "native_evaluations": len(official) * len(methods),
        "cluster_diagnostics": {
            "evidence": _cluster_diagnostic(groups),
            "all_sessions": _cluster_diagnostic(benchmark.clusters(all_sessions)),
        },
        "by_type": {},
    }
    types = {item["question_id"]: item["question_type"] for item in raw}
    for name, rows, multi in [("test", test, "multi"), ("official", official, "official_multi")]:
        report[name] = summarize(rows, scores)
        report[multi] = summarize([row for row in rows if len(row.evidence) > 1], scores)
        subsets = defaultdict(list)
        for row in rows:
            subsets[types[row.qid]].append(row)
        report["by_type"][name] = {kind: summarize(subset, scores)
                                   for kind, subset in subsets.items()}
    report.update(_comparisons(test, scores, methods, groups))
    return report
