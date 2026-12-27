"""Run from AgentMem with python -B -m experiments.decision_memory.retrieval.run."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import benchmark as data, bridge, compression


EXPECTED = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
BASES = ["bm25", "minilm", "rrf"]
ROUNDS = {
    "M1": ["bm25_32", "prefix", "positive", "hand", "hard", "no_penalty"],
    "M2": ["symmetric", "shuffled", "cooccurrence", "two_stage", "mmr"]
}


def save(file, obj):
    file.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf8")


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def evaluator(path):
    spec = importlib.util.spec_from_file_location("official_lme_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # np.asfarray was removed in numpy 2. Rebind only inside this evaluator.
    if not hasattr(np, "asfarray"):
        module.np = SimpleNamespace(asfarray=lambda x: np.asarray(x, dtype=float),
                                    sum=np.sum, log2=np.log2, arange=np.arange)
    return module.evaluate_retrieval


def native_bm25(ex, bm25):
    corpus = [doc.split(" ") for doc in ex.docs]
    return bm25(corpus).get_scores(ex.query.split(" "))


def fuse(a, b):
    return sum(1. / (61. + np.argsort(rank[::-1])) for rank in [np.argsort(a), np.argsort(b)])


def summarize(rows, scores):
    methods = list(scores[rows[0].qid])
    matrix = {name: np.array([scores[row.qid][name] for row in rows]) for name in methods}
    result = {}
    for name, arr in matrix.items():
        any5, all5, ndcg = arr.mean(axis=0).tolist()
        result[name] = {"n": len(rows), "correct": int(arr[:, 1].sum()),
                        "all": all5, "ndcg": ndcg, "any": any5}
    return result


def compare(rows, scores):
    groups = data.clusters(rows)
    def values(method):
        return [scores[ex.qid][method][1] for ex in rows]
    return {method: {base: data.paired(values(method), values(base), groups)
                     for base in BASES + controls} for method, controls in ROUNDS.items()}


def trim(order):
    return list(map(int, order[:5]))


def run(opts):
    out = opts.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "deps").exists():
        sys.path.insert(0, str(out / "deps"))
    from rank_bm25 import BM25Okapi
    t0 = time.perf_counter()
    if data.digest(opts.data) != EXPECTED:
        raise ValueError("Expected LongMemEval-S cleaned LFS revision 98d7416")
    dev, test, audit = data.split(read(opts.data))
    evaluate = evaluator(opts.evaluator)
    rows = dev + test
    all_docs = sum(len(ex.docs) for ex in rows)
    cache = out / "lexical.json"
    fingerprint = sha256(b"".join(Path(f).read_bytes() for f in
                                  [__file__, data.__file__, compression.__file__])).hexdigest()
    if opts.resume:
        prep = read(cache)
        if prep["code"] != fingerprint:
            raise ValueError("Rerun without --resume after a code change")
    else:
        model, stats = compression.train(dev, BM25Okapi, LogisticRegression)
        prep = {"model": model, "stats": stats, "code": fingerprint, "scores": {}, "ranks": {}}
        for i, ex in enumerate(rows):
            indices = compression.write(ex.docs, model)
            if any(index.nbytes != 260 * len(ex.docs) for index in indices.values()):
                raise AssertionError("M1 byte mismatch")
            prep["scores"][ex.qid] = native_bm25(ex, BM25Okapi).tolist()
            prep["ranks"][ex.qid] = {k: trim(o) for k, o in
                                     compression.retrieve(indices, ex.query, model).items()}
            if i % 100 == 0:
                print("lexical", i, "of", len(rows), flush=True)
        prep["elapsed"] = time.perf_counter() - t0
        save(cache, prep)
    if opts.prepare:
        print("Development only", prep["stats"])
        return
    dense = read(opts.dense)
    dense_meta = read(opts.dense.with_suffix(".meta.json"))
    if dense_meta["input_sha256"].lower() != EXPECTED:
        raise ValueError("Mismatched MiniLM source file")
    if dense_meta["scores_sha256"].lower() != data.digest(opts.dense):
        raise ValueError("Mismatched MiniLM score file")
    fused, ranks, scores = {}, {}, {}
    for ex in rows:
        q = ex.qid
        a, b = np.array(prep["scores"][q]), np.array(dense[q])
        if a.shape != b.shape or len(a) != len(ex.docs) or not np.isfinite(b).all():
            raise ValueError("Mismatched dense scores")
        fused[q] = fuse(a, b)
        ranks[q] = dict(prep["ranks"][q])
        for name, signal in zip(BASES, [a, b, fused[q]]):
            ranks[q][name] = trim(np.argsort(signal)[::-1])
    model, stats = bridge.train(dev, fused, LogisticRegression)
    report = {"data_sha256": EXPECTED, "evaluator_sha256": data.digest(opts.evaluator),
              "dense_sha256": data.digest(opts.dense), "split": audit,
              "M1": {"training": prep["stats"], "model": prep["model"]},
              "M2": {"training": stats, "model": model},
              "cost": {"indexed_sessions_dev_and_test": all_docs, "M1_bytes_per_session": 260,
                       "M2_additional_bytes_per_session": 96, "bridge_slots_max": 5*16,
                       "dev_and_test_reader_calls_per_variant": len(rows),
                       "test_user_utf8_bytes": sum(len(d.encode()) for r in test for d in r.docs),
                       "test_short_sessions": sum(len(compression.tokenize(d)) <= 32
                                                  for r in test for d in r.docs)}}
    for name, group in [("dev", dev), ("test", test)]:
        for ex in group:
            q = ex.qid
            graphs = bridge.write(ex.docs, ex.dates, model)
            if any(g.nbytes != 96 * len(ex.docs) for g in graphs.values()):
                raise AssertionError("M2 byte mismatch")
            extra = bridge.retrieve(graphs, fused[q])
            pool = set(np.argsort(fused[q])[::-1][:20])
            if any(not set(order).issubset(pool) for order in extra.values()):
                raise AssertionError("Candidate budget mismatch")
            ranks[q].update({k: trim(v) for k, v in extra.items()})
            scores[q] = {}
            for method, order in ranks[q].items():
                if len(set(order)) != 5:
                    raise AssertionError("Wrong output size")
                native = evaluate(order, sorted(ex.evidence), ex.ids, k=5)
                if not np.allclose(native, data.metrics(order, ex), rtol=0, atol=1e-12):
                    raise AssertionError("Native score mismatch")
                scores[q][method] = list(map(float, native))
        report[name] = summarize(group, scores)
        if name == "dev":
            ref = max(BASES, key=lambda k: (report[name][k]["all"], report[name][k]["ndcg"]))
            report["reference"] = ref
            save(out / "development.json", report)
    report["pairs"] = compare(test, scores)
    report["primary"] = {k: report["pairs"][k][ref] for k in ROUNDS}
    report["multi"] = summarize([ex for ex in test if len(ex.evidence) > 1], scores)
    report["cost"]["native_evaluations"] = sum(len(s) for s in scores.values())
    report["cost"]["bridge_pair_comparisons_test"] = sum(len(ex.docs)*(len(ex.docs)-1)//2 for ex in test)
    report["cost"]["lexical_elapsed"] = prep["elapsed"]
    report["cost"]["run_elapsed"] = time.perf_counter() - t0
    report["cost"]["resumed_lexical"] = opts.resume
    report["cost"]["python_source_bytes"] = sum(p.stat().st_size for p in Path(__file__).parent.glob("*.py"))
    # Audit only. Neither file is available to the write or retrieval methods.
    save(out / "predictions.json", {r.qid: {"ranks": ranks[r.qid], "metrics": scores[r.qid]}
                                    for r in test})
    save(out / "summary.json", report)
    print(json.dumps({"ref": ref, "primary": report["primary"], "test": report["test"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".aris/longmemeval/longmemeval_s_cleaned.json"))
    parser.add_argument("--dense", type=Path, default=Path(".aris/pilot35dense/scores.json"))
    parser.add_argument("--evaluator", type=Path, default=Path(".aris/lme-prep/longmem_eval.py"))
    parser.add_argument("--out", type=Path, default=Path(".aris/pilot35m"))
    parser.add_argument("--prepare", action="store_true", help="Write lexical ranks only")
    parser.add_argument("--resume", action="store_true", help="Reuse fixed lexical ranks")
    run(parser.parse_args())
