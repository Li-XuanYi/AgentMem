"""Separate, descriptive BEAM 100K message retrieval transfer after LoCoMo training."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np

from . import banks, beam_data, index
from .data import ROOT, blocks, read, save, views
from .run import checksum, top5, verify

OUT = ROOT / "beam"


def prepare():
    """Only the text and question columns enter this path. Fixed encoder, no fit."""
    import torch
    from experiments.decision_memory.dense import minilm
    verify("fit")
    start = perf_counter()
    docs = beam_data.load(annotate=False, unit="message")
    OUT.mkdir(exist_ok=True, parents=True)
    vocabulary = {}
    def add(text):
        vocabulary.setdefault(text, len(vocabulary))
    for episode in docs:
        for turns in episode["docs"]:
            add(" ".join(turns))  # unsegmented comparison only
            for fragment in blocks(turns):
                for text in views(fragment):
                    add(text)
        for q in episode["queries"]:
            add(q)
    minilm.BATCH_SIZE = 96
    torch.set_num_threads(7)
    print("encoding", len(vocabulary), flush=True)
    vectors, stats = minilm.encode(list(vocabulary), torch.device("cpu"))
    save(OUT/"inputs.json", docs)
    save(OUT/"vocabulary.json", vocabulary)
    np.save(OUT/"vectors.npy", vectors.numpy(), allow_pickle=False)
    save(OUT/"encoding.json", dict(**stats, seconds=perf_counter()-start, model=minilm.MODEL,
         revision=minilm.REVISION, source=beam_data.SHA256,
         files={p:checksum(OUT/p) for p in ("inputs.json", "vocabulary.json", "vectors.npy")}))


def predict():
    from rank_bm25 import BM25Okapi
    verify("fit")
    for name, sha in read(OUT/"encoding.json")["files"].items():
        if checksum(OUT/name) != sha:
            raise ValueError("BEAM input changed")
    episodes = read(OUT/"inputs.json")
    models = read(ROOT/"fit.json")["models"]
    keys = read(OUT/"vocabulary.json")
    vectors = np.load(OUT/"vectors.npy", mmap_mode="r", allow_pickle=False)
    def lookup(text):
        return vectors[keys[text]]
    measurements = banks.build(OUT/"bank", (r["docs"] for r in episodes), models, lookup)
    timings, offset, predictions = Counter(), 0, []
    for item in episodes:
        docs = item["docs"]
        ranked = []
        for q in item["queries"]:
            channels = banks.retrieve(OUT/"bank", offset, len(docs), lookup(q),
                                      sorted(index.words(q)), timings)
            ranked.append({m: top5(s) for m, s in channels.items()})
        predictions.append(ranked)
        offset += len(docs)
    save(OUT/"bounded.json", predictions)
    byte_tallies = Counter()
    for item, ranked in zip(episodes, predictions):
        docs = item["docs"]
        refs = index.references(docs, lookup)
        full = [" ".join(s) for s in docs]
        bm25 = BM25Okapi([text.split(" ") for text in full])
        matrix = np.stack([lookup(text) for text in full])
        for q, order in zip(item["queries"], ranked):
            vec = lookup(q)
            order["minilm"] = np.argsort(matrix @ vec)[::-1][:5].tolist()
            order["bm25"] = np.argsort(bm25.get_scores(q.split(" ")))[::-1][:5].tolist()
            extra, _ = index.unrestricted(refs, vec, sorted(index.words(q)))
            order.update({m: top5(s) for m, s in extra.items()})
            for method, positions in order.items():
                byte_tallies[method] += sum(refs[i][3] for i in positions)
    save(OUT/"predictions.json", predictions)
    save(OUT/"measurements.json", dict(build=measurements, total_returned_bytes=byte_tallies,
                                     read_seconds=timings))
    paths = [OUT/"encoding.json", OUT/"inputs.json", OUT/"predictions.json",
             OUT/"bounded.json", ROOT/"fit.seal.json", *banks.files(OUT/"bank"),
             Path(__file__), Path(beam_data.__file__)]
    save(OUT/"seal.json", {p.as_posix(): checksum(p) for p in paths})


def score():
    from experiments.decision_memory.retrieval.benchmark import paired
    verify("fit")
    for filename, digest in read(OUT/"seal.json").items():
        if checksum(Path(filename)) != digest:
            raise ValueError("changed predictions or inputs")
    raw = beam_data.load(annotate=True, unit="message")
    blind = read(OUT/"inputs.json")
    ranks = read(OUT/"predictions.json")
    if len(raw) != len(blind) or len(ranks) != len(raw):
        raise ValueError("episode count mismatch")
    methods = sorted(ranks[0][0])
    labels, groups, hits, any_hit = [], [], [], []
    total = 0
    for group, (item, order, texts) in enumerate(zip(raw, ranks, blind)):
        if {k: item[k] for k in ("queries", "docs")} != texts:
            raise ValueError("BEAM input differs from that used at prediction")
        if len(order) != len(item["queries"]) or len(order) != len(item["evidence"]):
            raise ValueError("question count mismatch")
        for pred, gold in zip(order, item["evidence"]):
            total += 1
            if sorted(pred) != methods or any(len(p) != 5 or len(set(p)) != 5 or
               min(p) < 0 or max(p) >= len(item["docs"]) for p in pred.values()):
                raise ValueError("invalid predictions")
            if gold is None:
                continue
            labels.append(len(gold))
            groups.append(group)
            hits.append([set(gold).issubset(pred[m]) for m in methods])
            any_hit.append([bool(set(gold).intersection(pred[m])) for m in methods])
    size = np.asarray(labels)
    values = np.asarray(hits, int)
    any_values = np.asarray(any_hit, int)
    if (len(raw), total, len(labels)) != (20, 400, 354):
        raise ValueError("unexpected BEAM coverage")
    report = dict(total=total, eligible=len(labels), families=len(set(groups)),
                  evidence_counts=dict(Counter(labels)), results={}, paired={})
    for label, subset in (("all", size>0), ("single", size==1),
                          ("multi_feasible", (size>=2)&(size<=5)), ("over_five", size>5)):
        report["results"][label] = {
            name: dict(n=int(subset.sum()), correct=int(values[subset, j].sum()),
                       any=int(any_values[subset, j].sum())) for j,name in enumerate(methods)}
    for method in ("w1","w3"):
        report["paired"][method] = {other: paired(values[:,methods.index(method)],
                                                 values[:,i], np.asarray(groups))
                                    for i,other in enumerate(methods) if other != method}
    save(OUT/"summary.json", report)
    print(report["results"]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "predict", "score"))
    args = parser.parse_args()
    {"prepare": prepare, "predict": predict, "score": score}[args.stage]()
