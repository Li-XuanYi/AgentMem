"""After scoring only. Inspect the frozen no_local ablation and power limits."""
import argparse

import numpy as np

from . import data, index, run
from .data import ROOT, TARGET, HASH, read, save

SIZE = 2 * index.DIM
SLIM = ROOT / "slim.bin"


def record(turns, lookup):
    chunks = np.asarray([lookup(text) for text in data.blocks(turns)], np.float32)
    direction = index.unit(chunks.mean(axis=0))
    return (index.quantize(direction).tobytes()
            + index.bloom(index.words(" ".join(turns))).tobytes())


def build():
    run.verify("build")
    run.verify("predict")
    lookup = run.Cache()
    with SLIM.open("wb") as out, (ROOT/"bank/half.bin").open("rb") as baseline:
        out.write(bytes(index.HEADER))
        baseline.seek(index.HEADER)
        for item in read(TARGET, HASH[TARGET]):
            for turns in data.target_inputs(item):
                block = record(turns, lookup)
                full = baseline.read(index.BYTES)
                if len(full) != index.BYTES or full[:index.DIM]+full[-index.DIM:] != block:
                    raise AssertionError("inconsistent record")
                out.write(block)
        if baseline.read(1):
            raise AssertionError("unexpected extra record")


def channels(block, n, query, terms):
    if len(block) != n * SIZE:
        raise ValueError("invalid number of bytes")
    rows = np.frombuffer(block, np.uint8).reshape(n, SIZE)
    dense = index.unit(rows[:, :index.DIM].view(np.int8).astype(np.float32))
    g = np.einsum("nd,d->n", dense, np.asarray(query, np.float32), optimize=False)
    lex = index.lexical(index.presence(rows[:, index.DIM:], terms))
    return g, lex


def rank(g, lex):
    return run.top5((2*g + lex)/3)


def replay(stream, packets):
    if stream.read(index.HEADER) != bytes(index.HEADER):
        raise ValueError("invalid header")
    result = []
    for count, terms, query in packets:
        result.append(rank(*channels(stream.read(count * SIZE), count, query, terms)))
    if stream.read(1):
        raise ValueError("unexpected trailing bytes")
    return result


def check():
    with SLIM.open("rb") as stream:
        orders = replay(stream, read(ROOT/"requests.json"))
    save(ROOT/"slim_top5.json", orders)
    if orders != [r["no_local"] for r in read(ROOT/"bounded.json")]:
        raise AssertionError("different no_local rankings")
    print("Identical ordered rankings", len(orders), SLIM.stat().st_size)


def p_floor(ceiling, hits):
    """Lower bound for any positive improvement under a two-sided sign test."""
    m = ceiling - hits
    if m < 0:
        raise ValueError("control lies outside the action class")
    return {"max_repairs": m, "p_floor_if_positive": 2.0 ** (1-m) if m else None}


def certificate(bounds, summary):
    from .score import CONTROLS
    ceiling = bounds["n"] - bounds["min_edits"]["half"]["impossible"]
    return dict(ceiling=ceiling, controls={
        name: p_floor(ceiling, summary["test"][name]["correct"]) for name in CONTROLS["w3"]})


def audit():
    from experiments.decision_memory.retrieval import benchmark
    for stage in ("fit", "build", "bounded", "predict"):
        run.verify(stage)
    raw = read(TARGET, HASH[TARGET])
    original = read(run.DENSE, run.DENSE_SHA)
    orders = read(ROOT/"slim_top5.json")
    previous = read(ROOT/"predictions.json")
    methods = ("minilm", "bm25", "rrf_original", "no_lexical", "half", "no_local",
               "full_mix", "w1", "w3", "whole_bloom", "whole_exact", "mean_exact")
    # These controls may read the original documents. They do not feed check().
    with SLIM.open("rb") as stream:
        stream.seek(index.HEADER)
        for row, order, packet in zip(raw, orders, read(ROOT/"requests.json"), strict=True):
            count, terms, query = packet
            qid = row["question_id"]
            g, bloom = channels(stream.read(count*SIZE), count, query, terms)
            if previous[qid]["no_local"] != order or rank(g, bloom) != order:
                raise AssertionError("replay mismatch")
            vocab = [index.words(" ".join(doc)) for doc in data.target_inputs(row)]
            exact = index.lexical(np.array([[word in v for word in terms] for v in vocab], bool))
            whole = np.asarray(original[qid])
            previous[qid].update(whole_bloom=rank(whole, bloom), whole_exact=rank(whole, exact),
                                 mean_exact=rank(g, exact))
    _, rows, _ = benchmark.split(raw)
    groups = benchmark.clusters(rows)
    hit = {m: [benchmark.metrics(previous[row.qid][m], row)[1] for row in rows]
           for m in methods}
    counts = {m: int(sum(values)) for m, values in hit.items()}
    summary = read(ROOT/"summary.json")
    for m in methods:
        if m in summary["test"] and counts[m] != summary["test"][m]["correct"]:
            raise AssertionError(m)
    pairs = {m: benchmark.paired(hit["no_local"], hit[m], groups)
             for m in methods if m != "no_local"}
    totals = read(ROOT/"costs.json")["totals"]
    shared = totals["raw_store_bytes"] + (totals["sessions"]+1)*8
    old_size = (ROOT/"bank/half.bin").stat().st_size
    if SLIM.stat().st_size != totals["sessions"] * SIZE + index.HEADER:
        raise ValueError("unexpected byte count")
    out = dict(post_hoc=True, questions=len(rows), identical_orders=len(orders), hits=counts,
               slim_vs=pairs, index_bytes=SLIM.stat().st_size, original_bytes=old_size,
               shared_bytes=shared, slim_sha256=run.checksum(SLIM),
               w3_sign_test=certificate(read(ROOT/"limits.json"), summary))
    save(ROOT/"compact.json", out)
    print(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("build", "check", "audit"))
    {"build": build, "check": check, "audit": audit}[cli.parse_args().stage]()
