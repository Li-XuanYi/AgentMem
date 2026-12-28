"""Fixed-width disk images. Each method has a separate 512-byte header and index."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from collections import Counter

import numpy as np

from . import credit, index

METHODS = ("half", "first_last", "farthest", "cluster", "w1", "w1_uniform",
           "w1_semantic", "w1_lexical", "w1_matched", "w1_shuffle", "w1_cut_only",
           "w1_weight_only", "w3", "w3_once",
           "w3_relevance", "w3_count", "w3_positive", "w3_shuffle", "w3_fixed")


def header(name, payloads):
    payload = payloads.get(name, b"")
    expected = (16 if name == "w3_fixed" else 48) if name.startswith("w3") else 0
    if len(payload) != expected:
        raise ValueError("missing or malformed policy")
    return payload.ljust(index.HEADER, b"\x00")


def restore(name, blob):
    if len(blob) != index.HEADER:
        raise ValueError("expected a fixed-width header")
    n = (2 if name == "w3_fixed" else 6) if name.startswith("w3") else 0
    if any(blob[n*8:]):
        raise ValueError("non-empty padding")
    return np.frombuffer(blob, "<f8", count=n).tolist()


def files(root):
    return [Path(root) / (m + ".bin") for m in METHODS]


def build(root, histories, models, lookup):
    """Accept only ordered session text. A separate process reads these images."""
    root.mkdir(exist_ok=True, parents=True)
    changed, lengths = Counter(), []
    payloads = credit.pack(models)
    start = perf_counter()
    with ExitStack() as stack:
        handles = {m: stack.enter_context(p.open("wb")) for m, p in zip(METHODS, files(root))}
        policies = {}
        for m, handle in handles.items():
            blob = header(m, payloads)
            handle.write(blob)
            if m.startswith("w3"):
                policies[m] = restore(m, blob)
        if policies != models:
            raise AssertionError("model serialization is not lossless")
        for docs in histories:
            lengths.append(len(docs))
            for turns in docs:
                packed = index.encode_document(turns, lookup, policies)
                if packed.keys() != handles.keys():
                    raise ValueError("incomplete records")
                for m, handle in handles.items():
                    handle.write(packed[m])
                    changed[m] += packed[m] != packed["half"]
            if len(lengths) % 50 == 0:
                print("write", len(lengths), round(perf_counter()-start, 1), flush=True)
    sizes = {m: file.stat().st_size for m, file in zip(METHODS, files(root))}
    if set(sizes.values()) != {index.HEADER + sum(lengths) * index.BYTES}:
        raise ValueError("bank size mismatch")
    return dict(seconds=perf_counter()-start, changes=dict(changed), file_bytes=sizes,
                dialogs=len(lengths), sessions=sum(lengths))


def read_records(path, offset, length):
    with path.open("rb") as f:
        f.seek(index.HEADER + offset * index.BYTES)
        buf = f.read(length * index.BYTES)
    if len(buf) != length * index.BYTES:
        raise ValueError("incomplete memory")
    return [buf[i:i+index.BYTES] for i in range(0, len(buf), index.BYTES)]


def retrieve(root, offset, length, query, terms, timings):
    """Reads the query and one history span, without an encoder or raw text store."""
    scores = {}
    for name, path in zip(METHODS, files(root)):
        start = perf_counter()
        records = read_records(path, offset, length)
        output = index.lookup_scores(records, query, terms, controls=(name == "half"))
        timings[name] += perf_counter()-start
        scores[name] = output.pop("mixed")
        scores.update(output)
    return scores
