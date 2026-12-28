"""Score only the supplied ten turns per question. No evidence or feedback."""
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.onebit.features import BASE, ROOT as CACHE, owners

ROOT = Path(".aris/intervals54")


def prepare(shortlists, packets, speakers, pools):
    """Index each candidate into the flattened named cache or the new pair list."""
    if not isinstance(shortlists, dict) or not shortlists:
        raise ValueError("expected a nonempty method map")
    n = len(pools)
    offsets = {}
    for name in sorted(shortlists):
        rows = shortlists[name]
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError(f"{name}: expected {n} shortlists")
        offsets[name] = np.empty((n, 10), dtype=np.int64)
    missing = {}
    i = 0
    for packet, turns in zip(packets, speakers, strict=True):
        if [t for _, t in turns] != packet["docs"]:
            raise ValueError("speaker alignment")
        for q in packet["queries"]:
            if i >= n:
                raise ValueError("pool and question counts differ")
            cached = {key: i*50+j for j, key in enumerate(pools[i]["pool"])}
            if len(cached) != 50 or len(pools[i]["pool"]) != 50:
                raise ValueError("expected 50 distinct cached positions")
            for name, indices in offsets.items():
                row = shortlists[name][i]
                if (not isinstance(row, list) or len(row) != 10
                        or any(type(k) is not int or not 0 <= k < len(turns) for k in row)
                        or len(set(row)) != 10):
                    raise ValueError(f"{name}, question {i}: expected ten distinct valid turns")
                for j, key in enumerate(row):
                    if key in cached:
                        indices[i, j] = cached[key]
                    else:
                        speaker, text = turns[key]
                        pair = q, f"{speaker}: {text}"
                        indices[i, j] = missing.setdefault(pair, 50*n + len(missing))
            i += 1
    if i != n:
        raise ValueError("pool and question counts differ")
    return offsets, list(missing)


def encode(items, model_path):
    """Same tokenization and stable length batching as experiments.onebit.named."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    start = perf_counter()
    torch.set_num_threads(7)
    if not items:
        return np.empty(0, np.float32), dict(tokens=0, cap=0, forward_seconds=0.)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True).eval()
    sequences = []
    for first in range(0, len(items), 2048):
        batch = tokenizer(items[first:first+2048], truncation=True, max_length=512,
                          return_attention_mask=False, return_token_type_ids=True)
        sequences.extend(dict(input_ids=i, token_type_ids=t) for i, t in
                         zip(batch["input_ids"], batch["token_type_ids"], strict=True))
    lengths = np.asarray([len(row["input_ids"]) for row in sequences])
    order = np.argsort(lengths, kind="stable")
    out = np.empty(len(items), np.float32)
    with torch.inference_mode():
        for j in range(0, len(order), 96):
            idx = order[j:j+96]
            inputs = tokenizer.pad([sequences[i] for i in idx], return_tensors="pt")
            out[idx] = model(**inputs).logits[:, 0].numpy()
            if j % 9600 == 0:
                print(j, len(order), round(perf_counter()-start, 1), flush=True)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite named scores")
    return out, dict(tokens=int(lengths.sum()), cap=int((lengths == 512).sum()),
                     forward_seconds=perf_counter()-start)


def rerank(shortlists, offsets, scores):
    # Gather only from the method's own ten turns. Ties retain dense rank.
    result = {}
    for name, indices in offsets.items():
        top = np.argsort(-scores[indices], axis=1, kind="stable")[:, :5]
        result[name] = np.take_along_axis(np.asarray(shortlists[name]), top, axis=1).tolist()
    return result


def main():
    from experiments.delivery_credit.cross import MODEL, EXPECTED, REVISION

    start = perf_counter()
    for name, digest in EXPECTED.items():
        if checksum(MODEL/name) != digest:
            raise ValueError("changed encoder weights or config")
    packets = read(BASE/"packets.json", read(BASE/"encoding.json")["files"]["packets.json"])["train"]
    pools = read(BASE/"pool.json", read(BASE/"pool_stats.json")["digest"])["train"]
    meta = read(CACHE/"named.json")
    if meta["revision"] != REVISION or checksum(CACHE/"named.npy") != meta["digest"]:
        raise ValueError("changed named score file or revision")
    old = np.load(CACHE/"named.npy", allow_pickle=False)
    if (len(packets) != 10 or len(pools) != 1527 or old.shape != (len(pools), 50)
            or old.size != meta["pairs"] or old.dtype != np.float32 or not np.isfinite(old).all()):
        raise ValueError("unexpected cohort or cached scores")
    digest = checksum(ROOT/"shortlist.json")
    shortlists = read(ROOT/"shortlist.json", digest)
    offsets, items = prepare(shortlists, packets, owners(), pools)
    pairs = sum(idx.size for idx in offsets.values())
    hits = sum(int((idx < old.size).sum()) for idx in offsets.values())
    print("pairs", pairs, "cached", hits, "new distinct", len(items), flush=True)
    new, stats = encode(items, MODEL)
    scores = np.concatenate((old.ravel(), new))
    save(ROOT/"reranked.json", rerank(shortlists, offsets, scores))
    stats.update(revision=REVISION, methods=len(offsets), questions=len(pools),
                 pairs=pairs, cached=hits, new_distinct=len(items), cache_digest=meta["digest"],
                 shortlist_digest=digest, digest=checksum(ROOT/"reranked.json"),
                 seconds=perf_counter()-start)
    save(ROOT/"encoder.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
