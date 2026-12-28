"""Feature-only packets. Rank candidates before simulating any coverage feedback."""
from pathlib import Path
import re

import numpy as np

from experiments.fragment_index.data import HASH, SOURCE, read
from experiments.fragment_index.run import checksum

BASE = Path(".aris/delivery38")
ROOT = Path(".aris/onebit53")
I, J = np.triu_indices(10, 1)


def owners():
    # No QA fields, dates, reference numbers or file order features.
    out = []
    for record in read(SOURCE, HASH[SOURCE]):
        c = record["conversation"]
        keys = sorted((s for s in c if re.fullmatch(r"session_\d+", s)),
                      key=lambda s: int(s.split("_")[1]))
        out.append([(event["speaker"].casefold(), event["text"]) for s in keys for event in c[s]])
    return out


def candidates(ids, group):
    """Keep eight. Fill from within-session neighbors present in the reranked pool."""
    pool = set(ids)
    take = list(ids[:8])
    for i in ids[:2]:
        for j in (i-1, i+1):
            if j in pool and group[j] == group[i] and j not in take:
                take.append(j)
    return np.asarray((take + [j for j in ids if j not in take])[:10])


def build(source, packet, q, row, logits):
    docs = packet["docs"]
    group = np.repeat(np.arange(len(packet["lengths"])), packet["lengths"])
    order = np.argsort(-logits, kind="stable")
    full = np.array(row["pool"])[order]
    ids = candidates(full, group)
    where = {i: j for j, i in enumerate(full)}
    rank = np.array([where[i] for i in ids])
    score = logits[order].astype(float)
    z = score[rank]
    a = np.array(row["upstream"], float)[order]
    a = (a - a.mean(0))/np.maximum(a.std(0), 1e-6)
    texts = [docs[i].casefold() for i in ids]
    name = np.array([source[i][0] if source else "" for i in ids])
    tokens = set(re.findall(r"\w+", q.casefold()))
    match = np.array([int(bool(n) and n in tokens) for n in name])
    first = np.array([bool(re.search(r"\b(i|my|me|we|our)\b", t)) for t in texts])
    second = np.array([bool(re.search(r"\b(you|your)\b", t)) for t in texts])
    ask = np.array(["?" in t for t in texts])
    length = np.log1p([len(t.encode()) for t in texts])
    same = group[ids, None] == group[ids][None, :]
    adjacent = same & (np.abs(ids[:, None]-ids) == 1)
    # All ten have known logits. Missing predecessors/successors receive zero signal.
    strength = np.exp((z-z.max())/2)
    before = (adjacent & (ids[None, :] < ids[:, None])) @ strength
    after = (adjacent & (ids[None, :] > ids[:, None])) @ strength
    x = np.column_stack((z/3, 1/(rank+1), a[rank], match, first, second, ask,
                         length-5, match*first, match*ask, before, after,
                         before*match, after*match, strength*match))
    x -= x.mean(0)
    close = 1/(1+np.abs(ids[I]-ids[J]))
    p = np.column_stack((adjacent[I,J], same[I,J], name[I] == name[J], close,
                         match[I]*match[J], (match[I]+match[J]) == 1,
                         strength[I]*strength[J], adjacent[I,J]*(ask[I] != ask[J]),
                         np.minimum(z[I],z[J])/3, np.abs(z[I]-z[J])/3))
    p -= p.mean(0)
    near = list(dict.fromkeys(j for i in ids for j in (i, i-1, i+1)
                             if j in ids and group[j] == group[i]))[:5]
    return dict(x=x, p=p, z=(z-z.mean())/2, ids=ids, cross=full[:5],
                speaker=ids[np.argsort(-match, kind="stable")[:5]], nearby=near,
                bm25=row["ref"]["bm25"], minilm=row["ref"]["minilm"])


def inputs():
    packets = read(BASE/"packets.json", read(BASE/"encoding.json")["files"]["packets.json"])
    rows = read(BASE/"pool.json", read(BASE/"pool_stats.json")["digest"])
    meta = read(BASE/"cross_stats.json")
    if checksum(BASE/"cross.npy") != meta["digest"]:
        raise ValueError("cross-encoder score file differs")
    values = np.load(BASE/"cross.npy", allow_pickle=False).reshape(-1, 50)
    named = owners()
    if list(packets)[:2] != ["train", "lme"] or len(named) != 10:
        raise ValueError("unexpected packet order")
    result, offset = [], 0
    for split in ("train", "lme"):
        group_rows = []
        for g, packet in enumerate(packets[split]):
            source = named[g] if split == "train" else None
            if source and [t for _, t in source] != packet["docs"]:
                raise ValueError("speaker alignment")
            for q in packet["queries"]:
                item = build(source, packet, q, rows[split][len(group_rows)], values[offset])
                group_rows.append(dict(group=g, **item))
                offset += 1
        if len(group_rows)*50 != meta["pair_counts"][split]:
            raise ValueError("query offsets differ")
        result.append({k: np.asarray([r[k] for r in group_rows]) for k in group_rows[0]})
    return result
