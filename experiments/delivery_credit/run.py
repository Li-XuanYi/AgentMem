"""Fit on LoCoMo; publish label-free rankings before scoring both targets."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from experiments.fragment_index.data import HASH, SOURCE, read, save
from experiments.fragment_index.index import unit, quantize
from experiments.fragment_index.run import checksum
from .inputs import ROOT, locomo, queries
from . import actions, d1, pool

HERE = Path(__file__).parent
CONTROLS = dict(d1=["d1_pair", "d1_uniform", "d1_hard", "d1_lsep", "d1_lr", "grid"],
                d2=["d2_single", "d2_direct", "d2_one_budget", "d2_additive"])
GRID = np.array([(c, s, 10-c-s) for c in range(10, -1, -1) for s in range(10-c, -1, -1)])/10
FILES = ["__init__.py", "inputs.py", "pool.py", "cross.py", "run.py", "actions.py",
         "d1.py", "receipt.py", "score.py", "PLAN.md", "D1.md", "RECEIPT.md", "SCORE.md"]


def seal(step, names):
    paths = [HERE/k for k in FILES] + [ROOT/k for k in names]
    save(ROOT/(step+".seal.json"), {f.resolve().relative_to(Path.cwd()).as_posix(): checksum(f)
                                    for f in paths})


def verify(step):
    for path, digest in read(ROOT/(step+".seal.json")).items():
        if checksum(Path(path)) != digest:
            raise ValueError(f"changed after {step}: {path}")


def features(group, row, logits, lookup):
    """Original text positions only restore chronology and break exact ties."""
    perm = np.argsort(-logits, kind="stable")
    ids = np.array(row["pool"])[perm]
    scores = logits[perm].astype(float)
    bm, sem, fused, lex = np.array(row["upstream"])[perm].T
    costs = np.array(row["costs"])[perm]
    groups = np.repeat(np.arange(len(group["lengths"])), group["lengths"])[ids]
    adjacent = (np.abs(ids[:, None]-ids) == 1) & (groups[:, None] == groups)
    strongest = np.max(np.where(groups[:, None] == groups, scores, -np.inf), axis=1)
    neighbor = np.max(np.where(adjacent, scores, scores.min()), axis=1)
    x = np.column_stack((scores, sem, bm, fused, lex, np.log(costs), strongest, neighbor,
                         1/(1.+perm)))
    deviation = x.std(axis=0)
    x = (x-x.mean(axis=0))/np.where(deviation > 1e-10, deviation, 1.)
    x[:, deviation <= 1e-10] = 0
    vecs = np.stack([lookup(group["docs"][i]) for i in ids])
    vectors = unit(quantize(vecs).astype(np.float32))
    return ids, (x, groups, vectors@vectors.T, costs)


def encoded(split):
    packets, lookup = pool.inputs()
    rows = read(ROOT/"pool.json", read(ROOT/"pool_stats.json")["digest"])
    meta = read(ROOT/"cross_stats.json")
    if checksum(ROOT/"cross.npy") != meta["digest"]:
        raise ValueError("cross scores changed")
    data = np.load(ROOT/"cross.npy", allow_pickle=False)
    start = sum(meta["pair_counts"][k] for k in list(packets)[:list(packets).index(split)])
    cursor = start
    groups = queries({split:packets[split]})
    for (_, _, _, group), row in zip(groups, rows[split], strict=True):
        n = len(row["pool"])
        yield (*features(group, row, data[cursor:cursor+n], lookup), row["ref"])
        cursor += n
    if cursor != start + meta["pair_counts"][split]:
        raise ValueError("inconsistent offsets")


def labels(ids, gold):
    positions = {int(j):i for i, j in enumerate(ids)}
    return sorted(positions.get(i, -1) for i in gold)


def gridsearch(xs, gold):
    counts = np.zeros(len(GRID), int)
    for x, g in zip(xs, gold, strict=True):
        first = np.argsort(-(GRID@x[:, :3].T), axis=1, kind="stable")[:, :5]
        counts += np.isin(first, g).sum(axis=1) == len(g)
    return GRID[counts.argmax()].tolist(), int(counts.max())


def fit():
    start = perf_counter()
    _, supports = locomo(read(SOURCE, HASH[SOURCE]))
    records = [(data, labels(ids, gold)) for (ids, data, _), gold in
               zip(encoded("train"), supports, strict=True)]
    covered = [(data, gold) for data, gold in records if -1 not in gold]
    xs = [data[0] for data, _ in covered]
    gold = [g for _, g in covered]
    costs = [data[-1] for data, _ in covered]
    first, d1_info = d1.fit(xs, gold, costs)
    weights, utility = gridsearch(xs, gold)
    second, d2_info = actions.fit(records)
    if len(covered) != d2_info["totals"]["reachable"]:
        raise AssertionError("inconsistent training subsets")
    models = dict(d1=first, d2=second, grid=weights)
    report = dict(models=models, d1=d1_info, d2=d2_info, grid_hits=utility,
                  training=len(records), covered=len(covered), seconds=perf_counter()-start)
    save(ROOT/"fit.json", report)
    seal("fit", ["fit.json", "encoding.json", "pool_stats.json", "cross_stats.json"])
    print("fit", len(records), len(covered), d2_info["opportunity"], flush=True)


def predict():
    verify("fit")
    models = read(ROOT/"fit.json")["models"]
    results, timing = {}, {}
    for split in ("lme", "beam"):
        start, out = perf_counter(), []
        for ids, (x, groups, similarities, _), ref in encoded(split):
            top = dict(ref, cross=ids[:5].tolist())
            values = d1.scores(models["d1"], x)
            values["grid"] = x[:, :3]@models["grid"]
            for name, scores in values.items():
                top[name] = ids[np.argsort(-scores, kind="stable")[:5]].tolist()
            for name, positions in actions.predict(models["d2"], x, groups, similarities).items():
                top[name] = ids[positions].tolist()
            out.append(top)
        results[split] = out
        timing[split] = perf_counter()-start
        print("rankings", split, len(out), len(out[0]), flush=True)
    save(ROOT/"predictions.json", results)
    save(ROOT/"timing.json", timing)
    seal("predict", ["predictions.json", "timing.json", "fit.seal.json"])


def score():
    from . import score as scorer
    verify("fit")
    verify("predict")
    packets, _ = pool.inputs()
    ranks = read(ROOT/"predictions.json")
    for name in ("lme", "beam"):
        result = scorer.evaluate(name, packets[name], ranks[name], CONTROLS)
        save(ROOT/(name+".json"), result)
        print(name, {k:v["correct"] for k,v in result["test"].items()}, flush=True)
    seal("score", ["predict.seal.json", "lme.json", "beam.json", "beam_refs.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "predict", "score"))
    {"fit":fit, "predict":predict, "score":score}[parser.parse_args().stage]()
