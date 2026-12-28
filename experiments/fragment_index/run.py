"""Separate fit, predict and score stages for the bounded-address study."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import credit, index, banks
from .data import HASH, ROOT, SOURCE, TARGET, read, save, target_inputs, training

HERE = Path(__file__).parent
DENSE = Path(".aris/pilot35dense/scores.json")
DENSE_SHA = "0e797e611d513b3cbd10201e06b041017b633373a28e162df1b476101fbaaec6"


def checksum(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def seal(stage, files):
    sources = [HERE / file for file in (
        "banks.py", "credit.py", "data.py", "index.py", "probe.py", "run.py", "score.py",
        "PLAN.md", "PROBE.md", "CREDIT.md", "SCORE.md", "AUDIT.md")]
    legacy = HERE.parent / "decision_memory"
    sources.extend([legacy/"dense/minilm.py", legacy/"retrieval/run.py", legacy/"retrieval/benchmark.py"])
    records = {f.as_posix(): checksum(f) for f in sorted(files + sources)}
    save(ROOT / (stage + ".seal.json"), records)


def verify(stage):
    for filename, digest in read(ROOT / (stage + ".seal.json")).items():
        if checksum(Path(filename)) != digest:
            raise ValueError(f"changed since {stage}: {filename}")


class Cache:
    """Deduplication is an offline speed optimization, never a feature."""
    def __init__(self):
        meta = read(ROOT / "encode.json")
        keys = read(ROOT / "texts.json", meta["texts"])
        if checksum(ROOT / "vectors.npy") != meta["vectors"]:
            raise ValueError("encoder cache changed")
        self.lookup = {key: i for i, key in enumerate(keys)}
        self.vec = np.load(ROOT / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if self.vec.shape != (len(self.lookup), index.DIM):
            raise ValueError("invalid encoder cache")

    def __call__(self, text):
        return self.vec[self.lookup[text]]


def history_at(model, dataset):
    """LoCoMo only. Fit never sees the held-out dialogue in this fold."""
    chosen = [credit.select(model, x) for x in dataset["X"]]
    outcomes = {}
    for key in ["half", *model]:
        scores = np.stack([
            s[:, max(1, (s.shape[1]+1)//2) - 1 if key == "half" else c[key]]
            for s, c in zip(dataset["S"], chosen)], axis=1)
        first = np.argsort(-scores, axis=1, kind="stable")[:, :5]
        hits = np.take_along_axis(dataset["Y"], first, axis=1).sum(axis=1)
        outcomes[key] = hits == dataset["Y"].sum(axis=1)
    base = outcomes["half"]
    return {k: dict(hit=int(v.sum()), n=len(base), repairs=int((v & ~base).sum()),
                    losses=int((~v & base).sum())) for k, v in outcomes.items()}


def fit():
    lookup = Cache()
    train, audit = training(read(SOURCE, HASH[SOURCE]))
    datasets = [index.training_inputs(docs, qa, lookup) for docs, qa in train]
    start = perf_counter()
    folds = []
    for i, held in enumerate(datasets):
        policy, _ = credit.fit(datasets[:i] + datasets[i+1:])
        folds.append(history_at(policy, held))
    models, credit_audit = credit.fit(datasets)
    payload = credit.pack(models)
    if set(payload) != set(models) or any(len(blob) > index.HEADER for blob in payload.values()):
        raise ValueError("policy header overflow")
    overall = {name: {k: sum(f[name][k] for f in folds) for k in folds[0][name]}
               for name in folds[0]}
    save(ROOT / "fit.json", dict(audit=audit, models=models, diagnostics=credit_audit,
         folds=folds, held_out=overall, header={k: len(v) for k, v in payload.items()},
         fit_seconds=perf_counter()-start))
    seal("fit", [SOURCE, ROOT/"fit.json", ROOT/"encode.json"])
    print("LoCoMo only", audit, overall, flush=True)


def top5(scores):
    return index.ranking(scores)[:5].tolist()


def build():
    verify("fit")
    raw = read(TARGET, HASH[TARGET])
    models = read(ROOT / "fit.json")["models"]
    lookup = Cache()
    stats = banks.build(ROOT/"bank", (target_inputs(r) for r in raw), models, lookup)
    # Supply a list of query packets independently of the writer. No IDs, old
    # content, scores, or labels can be used as model inputs during disk replay.
    packets = [(len(r["haystack_sessions"]), sorted(index.words(r["question"])),
                lookup(r["question"]).tolist()) for r in raw]
    save(ROOT/"requests.json", packets)
    save(ROOT/"build.json", stats)
    seal("build", [ROOT/"requests.json", ROOT/"fit.seal.json", ROOT/"build.json", *banks.files(ROOT/"bank")])


def predict():
    """Rank the bounded indices in a process separate from the index writer."""
    verify("build")
    offset, timing, predictions = 0, Counter(), []
    for count, terms, vec in read(ROOT/"requests.json"):
        scores = banks.retrieve(ROOT/"bank", offset, count, np.asarray(vec, np.float32), terms, timing)
        predictions.append({m: top5(s) for m, s in scores.items()})
        offset += count
    if offset != read(ROOT/"build.json")["sessions"]:
        raise ValueError("unexpected session count")
    save(ROOT/"bounded.json", predictions)
    save(ROOT/"reads.json", dict(timing))
    seal("bounded", [ROOT/"build.seal.json", ROOT/"bounded.json", ROOT/"reads.json"])


def compare():
    """Add unrestricted reference rankings only after saving the bounded results."""
    from rank_bm25 import BM25Okapi
    from experiments.decision_memory.retrieval.run import fuse
    verify("bounded")
    verify("build")
    lookup = Cache()
    raw = read(TARGET, HASH[TARGET])
    reference_scores = read(DENSE, DENSE_SHA)
    timing, stats, counts = Counter(), Counter(), Counter()
    sizes, occupied = defaultdict(list), []
    train, _ = training(read(SOURCE, HASH[SOURCE]))
    seen_train = {" ".join(" ".join(doc).lower().split()) for docs, _ in train for doc in docs}
    seen_q = {" ".join(q.lower().split()) for _, qa in train for q, _ in qa}
    queries, documents = set(), set()
    predictions = {r["question_id"]: result for r, result in zip(raw, read(ROOT/"bounded.json"), strict=True)}
    start = perf_counter()
    offset = 0
    for row in raw:
        qid = row["question_id"]
        docs = target_inputs(row)
        text = [" ".join(turns) for turns in docs]
        documents.update(" ".join(s.lower().split()) for s in text)
        stats["sessions"] += len(docs)
        q = row["question"]
        queries.add(" ".join(q.lower().split()))
        query = lookup(q)
        terms = sorted(index.words(q))
        ranks = predictions[qid]
        refs = index.references(docs, lookup)
        extra, hit = index.unrestricted(refs, query, terms)
        ranks.update({name: top5(values) for name, values in extra.items()})
        batch = banks.read_records(ROOT/"bank/half.bin", offset, len(docs))
        offset += len(docs)
        tables = index.unpack(batch)[1]
        approx = index.presence(tables, terms)
        if np.any(hit & ~approx):
            raise AssertionError("unexpected Bloom false negative")
        occupied.extend(np.unpackbits(tables, axis=1).mean(axis=1).tolist())
        stats["false_positive"] += int((~hit & approx).sum())
        stats["absent"] += int((~hit).sum())
        stats["raw_store_bytes"] += sum(r[3] for r in refs)
        stats["candidate_splits"] += sum(max(1, len(r[0])-1) for r in refs)
        stats["can_change"] += sum(len(r[0]) > 2 for r in refs)
        stats["chunks"] += sum(len(r[0]) for r in refs)
        stats["unrestricted_chunk_bytes"] += sum(r[0].nbytes for r in refs)
        for r in refs:
            counts[str(len(r[0]))] += 1
        t = perf_counter()
        bm = BM25Okapi([s.split(" ") for s in text]).get_scores(q.split(" "))
        timing["bm25_build_and_read"] += perf_counter() - t
        ranks["bm25"] = np.argsort(bm)[::-1][:5].tolist()
        if len(reference_scores[qid]) != len(docs):
            raise ValueError("MiniLM session count")
        original = np.asarray(reference_scores[qid])
        ranks["minilm"] = np.argsort(original)[::-1][:5].tolist()
        ranks["rrf_original"] = np.argsort(fuse(bm, original))[::-1][:5].tolist()
        for name, result in ranks.items():
            sizes[name].append(sum(refs[i][3] for i in result))
    save(ROOT / "predictions.json", predictions)
    save(ROOT / "costs.json", dict(python=platform.python_version(), numpy=np.__version__,
         seconds=perf_counter()-start, time_by_stage=dict(timing), totals=dict(stats),
         occupancy_mean=float(np.mean(occupied)), occupancy_p95=float(np.quantile(occupied, .95)),
         bloom_fpr=stats["false_positive"]/stats["absent"], counts=dict(counts),
         returned_bytes_per_query={k: float(np.mean(v)) for k,v in sizes.items()},
         train_overlap=dict(distinct_documents=len(documents & seen_train),
                            distinct_queries=len(queries & seen_q))))
    seal("predict", [TARGET, DENSE, ROOT/"bounded.seal.json", ROOT/"costs.json", ROOT/"predictions.json"])


def score():
    from .score import evaluate
    for stage in ("fit", "build", "bounded", "predict"):
        verify(stage)
    predictions = read(ROOT / "predictions.json")
    report = evaluate(predictions, read(TARGET, HASH[TARGET]))
    save(ROOT / "summary.json", report)
    for name, counts in report["test"].items():
        print(name, counts["correct"])
    print(report["primary"], report["mechanism"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "build", "predict", "compare", "score"))
    args = parser.parse_args()
    {"fit": fit, "build": build, "predict": predict, "compare": compare, "score": score}[args.stage]()


if __name__ == "__main__":
    main()
