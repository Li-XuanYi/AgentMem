"""Sealed pre-probe CATCH run. Execute as a module from the repository root."""

import argparse
import collections
import concurrent.futures
import datetime
import functools
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import time

HERE = Path(__file__).resolve().parent
DATA = Path(".aris/catch36data/data")
WORK = Path(".aris/catch36run")
SPLITS = ("source_native", "fresh")
BUDGET = 16384
WINDOW = "sliding_window_16k"
PRE = ("C1", "coverage", "table_lexical", "head_tail", WINDOW, "plain_window")
POST = ("rank_bm25_okapi", "lexical_single_shot")
PUBLIC = ("question", "state_legend", "action_choices", "output_contract")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def source_set(folder):
    return [path for path in (HERE.parent / folder).rglob("*.py")]


def lock(stage, paths, extra):
    files = {str(p.resolve().relative_to(Path.cwd()).as_posix()): digest(p) for p in paths}
    record = dict(files=files, completed=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  python=platform.python_version(), hashseed=os.environ.get("PYTHONHASHSEED"),
                  versions={s: importlib.metadata.version(s)
                            for s in ("numpy", "rank-bm25", "pyarrow", "tiktoken")}, **extra)
    path = WORK / (stage + ".json")
    with path.open("x", encoding="utf8") as fp:
        json.dump(record, fp, sort_keys=True, indent=2)
    print(stage, digest(path), flush=True)


def verify(stage):
    record = json.loads((WORK / (stage + ".json")).read_text(encoding="utf8"))
    for path, expected in record["files"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"changed after {stage}: {path}")
    return record


def keyed(rows):
    out = {}
    for row in rows:
        key = row["case_id"]
        if not key or key in out:
            raise ValueError("empty or duplicate case")
        out[key] = row
    return out


def parquet(kind, split):
    import pyarrow.parquet as pq

    result = keyed(pq.read_table(DATA / kind / f"{split}.parquet").to_pylist())
    if len(result) != 320:
        raise ValueError("incomplete release")
    return result


def records(path):
    with path.open(encoding="utf8") as fp:
        for row in fp:
            yield json.loads(row)


@functools.lru_cache(maxsize=1)
def encoding():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def count(text):
    return len(encoding().encode_ordinary(text))


def event_text(event):
    header = "[event={event_id} role={role} sequence={sequence_index}]".format_map(event)
    return header + "\n" + event["content"]


def plain(events, ids):
    return "\n".join(events[i]["content"] for i in ids)


def bounded(text, n):
    if not text.strip() or n > BUDGET:
        raise ValueError(f"empty or over-budget artifact ({n})")


def pack(parts, ranking, measure, suffix=False, separator="\n\n", limit=BUDGET):
    """Author's additive length pass and final joined-length correction."""
    ids = []
    available = limit
    for i in ranking:
        cost = measure(parts[i]) + (measure(separator) if ids else 0)
        if cost <= available:
            ids.append(i)
            available -= cost
        elif suffix:
            break
    ids.sort()
    while ids:
        total = measure(separator.join(parts[i] for i in ids))
        if total <= limit:
            return ids, total
        ids.pop(0 if suffix else -1)
    raise ValueError("no complete event fits")


def public_events(row):
    events = [{k: e[k] for k in ("content", "event_id", "role", "sequence_index")}
              for e in row["events"]]
    if (not events or len({e["event_id"] for e in events}) != len(events)
            or any(a["sequence_index"] >= b["sequence_index"] for a, b in zip(events, events[1:]))
            or row["active_context_budget_tokens"] != BUDGET):
        raise ValueError("invalid stream or budget")
    return events


def commit_one(row):
    from experiments.credit_tests.catch_policy import select, structure

    events = public_events(row)
    # No cached texts shared across examples. Cached token measurements cannot
    # be queried by index, and the compressor has no access to discarded text.
    measure = functools.lru_cache(maxsize=512)(count)
    selected = select(events, row["checkpoint_event_ids"], BUDGET, measure)
    if set(selected) != set(PRE[:4]):
        raise ValueError("policy outputs changed")
    ids, window_cost = pack([event_text(e) for e in events], reversed(range(len(events))),
                            measure, suffix=True)
    selected[WINDOW] = ids
    selected["plain_window"], _ = pack([e["content"] for e in events],
                                       reversed(range(len(events))), measure, True, "\n")
    texts, audit = {}, {}
    for name, ids in selected.items():
        if sorted(set(ids)) != ids or not ids or ids[0] < 0 or ids[-1] >= len(events):
            raise ValueError(f"bad retained set for {name}")
        text = plain(events, ids)
        n = measure(text)
        bounded(text, n)
        texts[name] = text
        audit[name] = dict(ids=ids, tokens=n, charged=window_cost if name == WINDOW else n)
    return dict(case_id=row["case_id"], texts=texts, audit=audit, table=structure(events))


def bm25_pack(parts, ranking, measure, limit=BUDGET):
    """Use the exact joined cost, including merges at separator boundaries.

    o200k has a tokenization boundary after a newline immediately before
    '[event='. With this header each nonterminal cost includes its separator.
    Check the resulting complete artifact against the tokenizer independently.
    """
    ids = []
    tails = [measure(x) for x in parts]
    bodies = [measure(x + "\n\n") for x in parts]
    used = 0
    last = -1
    for i in ranking:
        end = max(last, i)
        if used + bodies[i] + tails[end] - bodies[end] <= limit:
            ids.append(i)
            used += bodies[i]
            last = end
    ids.sort()
    total = measure("\n\n".join(parts[i] for i in ids))
    if not ids or total != used + tails[last] - bodies[last] or total > limit:
        raise ValueError("BM25 token verification failed")
    return ids, total


def retrieve(events, query):
    from rank_bm25 import BM25Okapi

    contents = [e["content"] for e in events]
    parts = [event_text(e) for e in events]
    measure = functools.lru_cache(maxsize=None)(count)

    def ascii_words(text):
        return re.findall("[a-z0-9_]+", text.lower())

    def terms(text):
        return {word.casefold() for word in re.findall(r"[^\W_]+", text)}

    def ordered(scores):
        return sorted(range(len(events)), key=lambda i: (scores[i], i), reverse=True)

    scores = BM25Okapi([ascii_words(x) for x in contents]).get_scores(ascii_words(query))
    bm25 = bm25_pack(parts, ordered(scores), measure)
    query_set = terms(query)
    hits = [query_set.intersection(terms(x)) for x in contents]
    frequency = collections.Counter(word for group in hits for word in group)
    weights = {s: math.log((len(parts) + 1) / (f + 0.5)) for s, f in frequency.items()}
    overlap = [sum(weights[s] for s in group) for group in hits]
    lexical = pack(parts, ordered(overlap), measure)
    return dict(zip(POST, (bm25, lexical)))


def invoke(text, probe):
    from experiments.credit_tests.catch_reader import answer

    try:
        result = answer(text, {key: probe[key] for key in PUBLIC})
        json.dumps(result, allow_nan=False)
        return dict(output=result)
    except Exception as exc:
        return dict(status="executor_error", error_type=type(exc).__name__)


def predict_one(payload):
    saved, row, probe = payload
    texts = saved["texts"]
    audit = saved["audit"]
    events = public_events(row)
    for name, (ids, charged) in retrieve(events, probe["question"]).items():
        text = plain(events, ids)
        n = count(text)
        bounded(text, n)
        texts[name] = text
        audit[name] = dict(ids=ids, tokens=n, charged=charged)
    predictions = {name: invoke(texts[name], probe) for name in PRE + POST}
    return dict(case_id=saved["case_id"], predictions=predictions, audit=audit, table=saved["table"])


def batches(stage, split):
    trajectories = parquet("trajectories", split)
    if stage == "commit":
        yield from trajectories.values()
        return
    probes = parquet("probes", split)
    for saved in records(WORK / f"commit-{split}.jsonl"):
        key = saved["case_id"]
        yield saved, trajectories.pop(key), probes.pop(key)
    if trajectories or probes:
        raise ValueError("inconsistent case sets")


def run(stage, workers):
    if stage == "score":
        verify("commit")
        verify("predict")
        from .evaluate import evaluate
        evaluate()
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / f"{stage}.json").exists():
        raise FileExistsError("sealed run already exists")
    files = [Path(__file__), HERE / "PLAN.md"]
    if stage == "commit":
        files += source_set("catch_policy")
        files += [DATA / "trajectories" / f"{s}.parquet" for s in SPLITS]
    else:
        verify("commit")
        files += source_set("catch_reader") + [WORK / "commit.json"]
        files += [DATA / "probes" / f"{s}.parquet" for s in SPLITS]
    frozen = {p: digest(p) for p in files}
    start = time.monotonic()
    function = commit_one if stage == "commit" else predict_one
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for split in SPLITS:
            path = WORK / f"{stage}-{split}.jsonl"
            files.append(path)
            with path.open("wb") as fp:
                for number, row in enumerate(pool.map(function, batches(stage, split)), 1):
                    fp.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                         allow_nan=False) + "\n").encode())
                    if number % 40 == 0:
                        print(stage, split, number, round(time.monotonic() - start, 2), flush=True)
            if number != 320:
                raise ValueError("incomplete pass")
    if frozen != {p: digest(p) for p in frozen}:
        raise ValueError("inputs changed during pass")
    lock(stage, files, dict(seconds=time.monotonic() - start, workers=workers, variants=640,
                            pre=PRE, post=POST, budget=BUDGET))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("commit", "predict", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.workers)
