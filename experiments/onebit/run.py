"""Simulate one log, train without labels, and seal predictions before scoring."""
import argparse
from time import perf_counter

import numpy as np

from experiments.exchange import native
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from .features import BASE, ROOT, inputs
from . import model as m

SEED = 5300
REFERENCES = ("cross", "bm25", "minilm", "speaker", "nearby")
RESULTS = ROOT/"reports"


def simulate(ids, seed):
    rows = [g for group in native.original() for _, _, g in group]
    if len(ids) != len(rows):
        raise ValueError("source alignment")
    out = {}
    for name, fixed in (("mixed", False), ("fixed", True)):
        mask = m.draw(len(ids), seed, fixed)
        reward = np.array([gold.issubset(pool[show.astype(bool)])
                           for gold, pool, show in zip(rows, ids, mask, strict=True)])
        out[name] = mask, reward
    return out


def privileged_labels(ids):
    return np.array([[key in gold for key in row]
                     for row, (_, _, gold) in zip(ids, sum(native.original(), []), strict=True)])


def predict(train, test, logs, fit, use, detailed=False):
    x, p, z = (train[k][fit] for k in ("x","p","z"))
    new = [test[k][use] for k in ("x","p","z")]
    mask, reward = (a[fit] for a in logs["mixed"])
    params = m.fit_moments(x, p, mask, reward)
    scores = m.moment_scores(params, *new[:2])
    extra = {}
    for name, mode in (("B","pair"), ("point","point"), ("product","product"), ("fixed5","pair")):
        if not detailed and name == "product":
            continue
        show, y = (a[fit] for a in logs["fixed" if name == "fixed5" else "mixed"])
        theta = m.fit_latent(x, p, z, show, y, mode)
        scores[name] = m.latent_scores(theta, *new, mode)
        extra[name] = theta
        if name == "B":
            u, v = scores[name]
            scores["marginal"] = (u + v @ m.INCIDENCE, None)
    ids = test["ids"][use]
    pred = {name: np.take_along_axis(ids, m.optimize(*s), axis=1) for name, s in scores.items()}
    return pred, extra


def run(source, target, seed):
    start = perf_counter()
    detailed = seed == SEED
    logs = simulate(source["ids"], seed)
    held = {}
    parameters = {}
    n = len(source["ids"])
    for fold in range(10):
        use = source["group"] == fold
        if not use.any() or use.all():
            raise ValueError("empty split")
        predictions, fit = predict(source, source, logs, ~use, use, detailed)
        for name, rows in predictions.items():
            held.setdefault(name, np.full((n,5), -1, int))[use] = rows
        parameters.update({f"{fold}_{key}": value for key, value in fit.items()})
    transfer, fit = predict(source, target, logs, slice(None), slice(None), detailed)
    parameters.update({f"all_{key}": value for key, value in fit.items()})
    if detailed:
        gold = privileged_labels(source["ids"])
        held["full"] = np.full((n, 5), -1, int)
        for fold in range(11):
            ext = fold == 10
            data = target if ext else source
            use = slice(None) if ext else source["group"] == fold
            train = slice(None) if ext else ~use
            w = m.fit_full(source["x"][train], source["z"][train], gold[train])
            pos = m.optimize(data["z"][use] + data["x"][use] @ w[:-1])
            rows = np.take_along_axis(data["ids"][use], pos, axis=1)
            if ext:
                transfer["full"] = rows
            else:
                held["full"][use] = rows
    for out, data in ((held, source), (transfer, target)):
        out.update({name: data[name] for name in REFERENCES})
        for key, rows in out.items():
            if key not in ("bm25", "minilm") and not np.all(
                    (rows[:, :, None] == data["ids"][:, None, :]).any(axis=2)):
                raise ValueError("record outside the common pool")
    saved = {}
    for key, payload in (("source", held), ("target", transfer), ("params", parameters)):
        file = ROOT/f"{seed}_{key}.npz"
        np.savez(file, **payload)
        saved[key] = checksum(file)
    stats = {k: dict(shown=int(a.sum()), successes=int(b.sum()),
                      sizes=np.bincount(a.sum(1).astype(int), minlength=6)[3:].tolist())
             for k, (a,b) in logs.items()}
    save(ROOT/f"{seed}.json", dict(seed=seed, digests=saved, logs=stats))
    print(seed, "predictions saved", round(perf_counter()-start, 2), flush=True)


def score(seed, source, target, packets):
    from .evaluate import evaluate, compare
    manifest = read(ROOT/f"{seed}.json")
    pred = {}
    for key, digest in manifest["digests"].items():
        file = ROOT/f"{seed}_{key}.npz"
        if checksum(file) != digest:
            raise ValueError("changed prediction file")
        with np.load(file, allow_pickle=False) as blob:
            pred[key] = dict(blob)
    log = simulate(source["ids"], seed)
    sizes = np.array([len(g) for group in native.original() for _, _,g in group])
    counts = {}
    for k, mask in (("1", sizes==1), ("2", sizes==2), ("3+", sizes>=3)):
        counts[k] = dict(n=int(mask.sum()), **{arm: int(y[mask].sum()) for arm, (_,y) in log.items()})
    report = evaluate(pred["source"], pred["target"], packets, source["ids"], target["ids"])
    if seed == SEED:
        folds = report["locomo"]["folds"]
        report["contrasts"] = {f"{a}-{b}": compare(folds, a, b)
                               for a, rivals in (("A", ("flat","direct","additive")),
                                                ("B", ("point","product","marginal","fixed5","direct","speaker")))
                               for b in rivals}
        report["equal_sets"] = {f"{a}-{b}": int(np.all(
            np.sort(pred["source"][a], axis=1) == np.sort(pred["source"][b], axis=1), axis=1).sum())
            for a, b in (("A","flat"),("B","marginal"),("B","point"),("B","product"))}
        save(RESULTS/"primary.json", dict(logs=manifest["logs"], strata=counts, **report))
    return dict(seed=seed, successes=manifest["logs"]["mixed"]["successes"],
                macro={k: r["macro"] for k, r in report["locomo"]["methods"].items()},
                transfer={k: r["correct"] for k, r in report["lme"]["test"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["predict","score"])
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    source, target = inputs()
    seeds = range(SEED, SEED + args.n)
    if args.phase == "predict":
        for seed in seeds:
            run(source, target, seed)
    else:
        packets = read(BASE/"packets.json")["lme"]
        results = []
        for seed in seeds:
            results.append(score(seed, source, target, packets))
            print(seed, "scored", flush=True)
        save(RESULTS/"seeds.json", results)


if __name__ == "__main__":
    main()
