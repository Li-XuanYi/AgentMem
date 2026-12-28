"""Shared, label-free retrieval and fixed reference rankings."""
from collections import Counter
from time import perf_counter

import numpy as np
from experiments.fragment_index.data import read, save
from experiments.fragment_index.index import unit, quantize, lexical, words
from experiments.fragment_index.run import checksum
from .inputs import ROOT


def inputs():
    for name, digest in read(ROOT/"encoding.json")["files"].items():
        if checksum(ROOT/name) != digest:
            raise ValueError("changed encoder inputs")
    packets = read(ROOT/"packets.json")
    keys = read(ROOT/"vocab.json")
    vectors = np.load(ROOT/"vectors.npy", mmap_mode="r", allow_pickle=False)
    return packets, lambda text: vectors[keys[text]]


def ranks(scores):
    return np.argsort(scores)[::-1]


def combine(a, b):
    return 1/(61+ranks(a).argsort()) + 1/(61+ranks(b).argsort())


def window(anchor, total):
    start = min(max(0, anchor-2), max(0, total-5))
    return list(range(int(start), min(int(start+5), total)))


def channels(packet, lookup):
    from rank_bm25 import BM25Okapi
    raw = packet["docs"]
    vectors = np.stack([lookup(t) for t in raw])
    dense = unit(quantize(vectors).astype(np.float32))
    bm25 = BM25Okapi([t.split(" ") for t in raw])
    groups = np.repeat(np.arange(len(packet["lengths"])), packet["lengths"])
    if len(groups) != len(raw):
        raise ValueError("bad group sizes")
    vocab = [words(s) for s in raw]
    costs = np.array([1+len(t.encode()) for t in raw])
    for q in packet["queries"]:
        query = lookup(q)
        terms = sorted(words(q))
        bm = bm25.get_scores(q.split(" "))
        sem = dense @ query
        rrf = combine(bm, sem)
        lex = lexical(np.array([[t in v for t in terms] for v in vocab], bool))
        pool = ranks(rrf)[:50]
        hybrid = (2*sem+lex)/3
        by_group = np.full(len(packet["lengths"]), -np.inf)
        np.maximum.at(by_group, groups, hybrid)
        # Hierarchical control: best turn per session before second turns.
        sequence = ranks(hybrid)
        seen = Counter()
        level = np.empty(len(raw), int)
        for j in sequence:
            level[j] = seen[groups[j]]
            seen[groups[j]] += 1
        diverse = np.lexsort((-hybrid, -by_group[groups], level))
        ref = {k:ranks(v)[:5].tolist() for k,v in
               dict(bm25=bm, minilm=vectors@query, int8=sem, rrf=rrf,
                    lexical=lex, hybrid=hybrid).items()}
        ref.update(window=window(int(pool[0]), len(raw)), grouped=diverse[:5].tolist())
        yield dict(ref=ref, pool=pool.tolist(), costs=costs[pool].tolist(),
                   upstream=np.stack([bm, sem, rrf, lex], axis=1)[pool].tolist())


def main():
    start = perf_counter()
    datasets, lookup = inputs()
    out, stats = {}, {}
    for name, packets in datasets.items():
        out[name], counts = [], Counter()
        for packet in packets:
            n = len(packet["docs"])
            counts["raw_bytes"] += sum(len(t.encode()) for t in packet["docs"])
            counts["offsets"] += 8*(n+1)
            counts["group_lengths"] += 4*len(packet["lengths"])
            counts["int8_index"] += 384*n
            for row in channels(packet, lookup):
                counts["documents_scored"] += n
                counts["pairs"] += len(row["pool"])
                counts["cross_text_bytes"] += sum(c-1 for c in row["costs"])
                out[name].append(row)
        stats[name] = dict(counts)
        print(name, stats[name], flush=True)
    save(ROOT/"pool.json", out)
    save(ROOT/"pool_stats.json", dict(seconds=perf_counter()-start, totals=stats,
                                       digest=checksum(ROOT/"pool.json")))


if __name__ == "__main__":
    main()
