"""Post-hoc scoring only. Caller freezes all rankings before invoking evaluate."""
import ast
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from experiments.decision_memory.retrieval import benchmark
from experiments.fragment_index import beam_data, data, score as previous


ROOT = Path(__file__).resolve().parents[2]
BEAM_REFS = ROOT / ".aris/delivery38/beam_refs.json"
RUNNER = ROOT / ".aris/lme-prep/run_retrieval.py"
RUNNER_SHA256 = "efd7fc5969a904717741fadca3c7dc73611ddbb2aaf3ef33117ebb6943b3e346"
BASES = ("bm25", "minilm", "rrf", "cross")
BRANCHES = ("d1", "d2")
BUDGETS = (1024, 2048, 4096, 8192)


@dataclass
class _Question:
    offset: int  # prediction row in the unfiltered input
    packet: int
    gold: set[int]
    sizes: list[int]
    cv: float
    test: bool = True
    ids: list[str] | None = None
    hashes: dict[int, str] | None = None

    def relevant(self):
        """Interface for benchmark.clusters, here on evidence turns only."""
        return self.gold


def _validate(packets, predictions, controls):
    if set(controls) != set(BRANCHES):
        raise ValueError("Specify the controls for both branches")
    required = set(BASES + BRANCHES)
    for branch, names in controls.items():
        if (not isinstance(names, (list, tuple)) or branch in names
                or len(names) != len(set(names))):
            raise ValueError("Invalid mechanism controls")
        required.update(names)
    if not packets or len(predictions) != sum(len(p["queries"]) for p in packets):
        raise ValueError("Predictions must cover every question in order")
    methods = None
    sizes = (len(p["docs"]) for p in packets for _ in p["queries"])
    for row, size in zip(predictions, sizes, strict=True):
        if (not isinstance(row, dict) or not required.issubset(row)
                or not all(isinstance(m, str) and m for m in row)):
            raise ValueError("Missing or invalid method names")
        if methods is None:
            methods = set(row)
        if set(row) != methods:
            raise ValueError("Inconsistent method sets")
        for order in row.values():
            if (not isinstance(order, (list, tuple)) or len(order) != 5
                    or any(not isinstance(i, Integral) or isinstance(i, bool)
                           or not 0 <= i < size for i in order)
                    or len(set(order)) != 5):
                raise ValueError("Expected five distinct valid original positions")
    if not methods:
        raise ValueError("No questions")
    return sorted(methods)


def _check_packet(packet, docs, lengths, queries):
    if (packet != dict(docs=docs, lengths=lengths, queries=queries)
            or any(type(n) is not int for n in packet["lengths"])):
        raise ValueError("Packet text, grouping or query order differs from source")
    sizes = [len(s.encode("utf-8")) for s in docs]
    return sizes, float(np.std(sizes) / np.mean(sizes)) if sum(sizes) else 0.0


def _authors():
    """Load the pinned pure indexing function without model/API dependencies."""
    if (benchmark.digest(RUNNER) != RUNNER_SHA256
            or benchmark.digest(previous.EVALUATOR) != previous.EVALUATOR_SHA256):
        raise ValueError("Unexpected LongMemEval author script SHA-256")
    from experiments.decision_memory.retrieval.run import evaluator

    tree = ast.parse(RUNNER.read_bytes())
    index, = [f for f in tree.body if isinstance(f, ast.FunctionDef)
              and f.name == "process_item_flat_index"]
    scope = {}
    exec(compile(ast.Module([index], type_ignores=[]), str(RUNNER), "exec"), scope)
    return scope[index.name], evaluator(previous.EVALUATOR)


def _turns(item, packet, position, test, index):
    docs, lengths, ids, marked = [], [], [], set()
    for sid, session, date in zip(item["haystack_session_ids"], item["haystack_sessions"],
                                  item["haystack_dates"], strict=True):
        texts, names, _ = index(session, "turn", sid, date)
        users = [t for t in session if t["role"] == "user"]
        if texts != [t["content"] for t in users] or len(names) != len(texts):
            raise ValueError("Author user-turn indexing mismatch")
        marked.update(len(docs) + i for i, t in enumerate(users) if t.get("has_answer"))
        docs.extend(texts)
        ids.extend(names)
        lengths.append(len(users))
    sizes, cv = _check_packet(packet, docs, lengths, [item["question"]])
    gold = {i for i, name in enumerate(ids) if "answer" in name}
    # Repeated distractor IDs cannot affect membership in the author's
    # correct_docs. Keep their positions and bytes. Evidence must be unique.
    if marked != gold or len(gold) != len({ids[i] for i in gold}):
        raise ValueError("Ambiguous turn IDs or inconsistent evidence labels")
    if "_abs" in item["question_id"] or not gold:
        return None
    hashes = {i: " ".join(docs[i].casefold().split()) for i in gold}
    return _Question(position, position, gold, sizes, cv, test, ids, hashes)


def _lme(packets):
    raw = data.read(ROOT / data.TARGET, data.HASH[data.TARGET])
    if len(packets) != 500 or len(raw) != 500:
        raise ValueError("Expected 500 LongMemEval-S packets")
    index, native = _authors()
    # Reuse the old session split only to verify membership. Rebuild turn groups.
    test, official, _, _ = previous._cohorts(raw)
    target = {r.qid for r in test}
    rows = {}
    for i, (item, packet) in enumerate(zip(raw, packets, strict=True)):
        qid = item["question_id"]
        row = _turns(item, packet, i, qid in target, index)
        if row is not None:
            rows[qid] = row
    if set(rows) != {r.qid for r in official} or len(target) != 334 or len(rows) != 419:
        raise ValueError("Unexpected LongMemEval-S turn cohorts")
    return [rows[r.qid] for r in official], native


def _beam(packets):
    refs = (data.read(BEAM_REFS) if BEAM_REFS.is_file()
            else beam_data.load(annotate=True, unit="message"))
    if len(packets) != 20 or len(refs) != 20:
        raise ValueError("Expected 20 BEAM conversations")
    rows = []
    for group, (source, packet) in enumerate(zip(refs, packets, strict=True)):
        docs, queries = source["docs"], source["queries"]
        if (any(len(doc) != 1 for doc in docs)
                or len(queries) != 20 or len(source["evidence"]) != len(queries)):
            raise ValueError("Unexpected BEAM message or question structure")
        sizes, cv = _check_packet(packet, [d[0] for d in docs], [1] * len(docs), queries)
        for j, ids in enumerate(source["evidence"]):
            if ids is None:
                continue
            if (not ids or any(type(i) is not int or not 0 <= i < len(docs) for i in ids)
                    or ids != sorted(set(ids))):
                raise ValueError("Invalid BEAM message references")
            rows.append(_Question(group * 20 + j, group, set(ids), sizes, cv))
    counts = Counter(len(row.gold) for row in rows)
    if (sum(len(p["docs"]) for p in packets) != 5732 or len(rows) != 354
            or len({r.packet for r in rows}) != 20 or sum(len(r.gold) for r in rows) != 1093
            or [counts[n] for n in range(1, 6)] != [102, 131, 25, 15, 31] or max(counts) != 16):
        raise ValueError("Unexpected BEAM reference distribution")
    return rows, None


# The author uses 1 / log2(rank) for rank >= 2. Rank one has unit weight.
WEIGHTS = 1.0 / np.log2([2, 2, 3, 4, 5])


def _score(row, order, native):
    hits = [i in row.gold for i in order]
    ideal = WEIGHTS[:len(row.gold)].sum()
    metrics = (int(any(hits)), int(row.gold.issubset(order)), float(WEIGHTS @ hits / ideal))
    if native is not None:
        result = native(order, sorted(row.ids[i] for i in row.gold), row.ids, k=5)
        if not np.allclose(result, metrics, atol=1e-12, rtol=0):
            raise AssertionError("Author turn metric mismatch")
        metrics = tuple(map(float, result))
    prefix = [0]
    for j, i in enumerate(order):
        prefix.append(prefix[-1] + row.sizes[i] + int(j > 0))
    values = [*metrics, prefix[-1]]
    for budget in BUDGETS:
        n = bisect_right(prefix, budget) - 1
        values.extend([int(row.gold.issubset(order[:n])), prefix[n]])
    return values


def _summary(values, methods):
    """Columns: any, all, ndcg, bytes, then (all, bytes) for each cap."""
    n = len(values)
    if not n:
        return {}
    totals = values.sum(axis=0)

    def delivery(row, hit, size):
        return dict(correct=int(row[hit]), all=float(row[hit] / n),
                    bytes_total=int(row[size]), bytes_mean=float(row[size] / n))

    return {
        m: dict(n=n, any=float(t[0] / n), ndcg=float(t[2] / n), **delivery(t, 1, 3),
                budgets={str(b): delivery(t, 4 + 2*j, 5 + 2*j) for j, b in enumerate(BUDGETS)})
        for m, t in zip(methods, totals, strict=True)
    }


def _cohort(report, key, rows, values, methods):
    counts = np.array([len(r.gold) for r in rows])
    cvs = np.array([r.cv for r in rows])
    median = float(np.median(cvs))
    masks = dict(multi=counts > 1, over_three=counts > 3, at_most_five=counts <= 5,
                 low_cv=cvs <= median, high_cv=cvs > median)
    report[key] = _summary(values, methods)
    report["audit"][key] = dict(n=len(rows), over_five=int(sum(counts > 5)), cv_median=median,
                                evidence_histogram=dict(Counter(str(n) for n in counts)))
    report["subsets"][key] = {name: _summary(values[mask], methods) for name, mask in masks.items()}


def _compare(report, methods, values, groups, controls):
    def pairs(column):
        scores = {m: values[:, j, column] for j, m in enumerate(methods)}
        return {m: {base: benchmark.paired(scores[m], scores[base], groups)
                    for base in dict.fromkeys((*BASES, *controls[m]))} for m in BRANCHES}

    report["pairs"] = full = pairs(1)
    report["budget_pairs"] = {str(b): pairs(4 + 2*j) for j, b in enumerate(BUDGETS)}
    if report["split"] == "lme":
        primary = {m: full[m]["cross"].copy() for m in BRANCHES}
        mechanism = {m: {b: full[m][b].copy() for b in controls[m]} for m in BRANCHES}
        previous._holm(primary.values())
        previous._holm(pair for branch in mechanism.values() for pair in branch.values())
        report.update(primary=primary, mechanism=mechanism)


def evaluate(split, packets, predictions, controls):
    """Return aggregate JSON only. See SCORE.md for frozen cohorts and comparisons."""
    if split not in ("lme", "beam"):
        raise ValueError("Expected 'lme' or 'beam'")
    methods = _validate(packets, predictions, controls)
    rows, native = _lme(packets) if split == "lme" else _beam(packets)
    values = np.array([[_score(r, predictions[r.offset][m], native) for m in methods] for r in rows])
    test = [r for r in rows if r.test]
    selected = values[[r.test for r in rows]]
    groups = benchmark.clusters(test) if split == "lme" else [r.packet for r in test]
    report = dict(split=split, questions=len(predictions), clusters=len(set(groups)),
                  native_evaluations=len(rows) * len(methods) if native else 0, audit={}, subsets={})
    _cohort(report, "test", test, selected, methods)
    if split == "lme":
        report.update(evaluator_sha256=previous.EVALUATOR_SHA256, runner_sha256=RUNNER_SHA256,
                      source_sha256=data.HASH[data.TARGET])
        _cohort(report, "official", rows, values, methods)
    else:
        report["references"] = "local_export" if BEAM_REFS.is_file() else "parquet"
    _compare(report, methods, selected, groups, controls)
    return report
