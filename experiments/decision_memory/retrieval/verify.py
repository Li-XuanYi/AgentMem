"""Check the adapter against the two unmodified author functions, offline."""
import argparse
import ast
from pathlib import Path
import sys
import numpy as np

from . import benchmark as data
from .run import EXPECTED, read, save


def official_functions(path, bm25):
    # Do not import heavyweight dense GPU dependencies or create network clients.
    if data.digest(path) != "efd7fc5969a904717741fadca3c7dc73611ddbb2aaf3ef33117ebb6943b3e346":
        raise ValueError("Supply the pinned original run_retrieval.py")
    tree = ast.parse(path.read_text(encoding="utf8"))
    body = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
            and node.name in {"process_item_flat_index", "run_flat_retrieval"}]
    if len(body) != 2:
        raise ValueError("Unexpected official functions")
    scope = {"np": np, "BM25Okapi": bm25}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope["process_item_flat_index"], scope["run_flat_retrieval"]


def verify(path, original, output):
    sys.path.insert(0, str(output / "deps"))
    from rank_bm25 import BM25Okapi
    if data.digest(path) != EXPECTED:
        raise ValueError("Mismatched source")
    make_index, retrieve = official_functions(original, BM25Okapi)
    raw = read(path)
    cache = read(output / "lexical.json")
    checked, nonanswer, eligible = 0, 0, 0
    for item in raw:
        ex = data.example(item)
        docs, ids = [], []
        for sid, session, ts in zip(item["haystack_session_ids"], item["haystack_sessions"],
                                    item["haystack_dates"], strict=True):
            texts, names, _ = make_index(session, "session", sid, ts)
            docs.extend(texts)
            ids.extend(names)
        correct = set(sid for sid in ids if "answer" in sid)
        if docs != ex.docs or ids != ex.ids or correct != ex.evidence:
            raise AssertionError("Adapter discrepancy")
        if "_abs" in ex.qid:
            continue
        has_target = any(t.get("has_answer") and t["role"] == "user"
                         for session in item["haystack_sessions"] for t in session)
        if bool(correct) != has_target:
            raise AssertionError("Author evaluation filter differs from adapter")
        nonanswer += not has_target
        eligible += bool(correct)
        if ex.qid in cache["scores"]:
            ranks = retrieve(None, ex.query, "flat-bm25", docs)
            np.testing.assert_array_equal(ranks, np.argsort(cache["scores"][ex.qid])[::-1])
            checked += 1
    if checked != len(cache["scores"]):
        raise AssertionError("Unmatched cache rows")
    audit = {"adapter_rows": len(raw), "non_abs_without_user_evidence": nonanswer,
             "eligible": eligible, "full_rankings_checked": checked,
             "official_runner_sha256": data.digest(original)}
    save(output / "author_check.json", audit)
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(".aris/longmemeval/longmemeval_s_cleaned.json"))
    p.add_argument("--original", type=Path, default=Path(".aris/lme-prep/run_retrieval.py"))
    p.add_argument("--out", type=Path, default=Path(".aris/pilot35m"))
    opts = p.parse_args()
    verify(opts.data, opts.original, opts.out)
