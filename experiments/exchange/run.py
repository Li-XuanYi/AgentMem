"""Sequential, hash-checked steps from frozen retrieval caches to aggregate scores."""
from argparse import ArgumentParser
from time import perf_counter

from experiments.delivery_credit import inputs, pool
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum

from . import model
from .design import HERE, ROOT, load, seal, verify

CODE = [HERE/f for f in ("__init__.py", "model.py", "objective.py", "run.py", "grade.py")]


def fit():
    verify("design")
    start = perf_counter()
    train = load("train")
    stats = model.labels(train)
    print(stats, flush=True)
    params, logs = model.train(train)
    save(ROOT/"fit.json", dict(params=params, optimization=logs, supervision=stats,
                               seconds=perf_counter()-start))
    seal("fit", CODE + [ROOT/"fit.json", ROOT/"design.seal.json"])


def validate():
    verify("design")
    verify("fit")
    d = load("train")
    model.labels(d)
    summary = model.validation(d)
    save(ROOT/"validation.json", summary)
    print(summary["total"], flush=True)


def predict():
    for stage in ("design", "fit"):
        verify(stage)
    params = read(ROOT/"fit.json")["params"]
    out, times = {}, {}
    for split in ("lme", "beam"):
        start = perf_counter()
        data = load(split)
        deltas = model.predict(params, data)
        entries = [{"ids": ids.tolist(), "scores": {m:v[i].tolist() for m,v in deltas.items()}}
                   for i, ids in enumerate(data["ids"])]
        out[split], times[split] = entries, perf_counter()-start
        print(split, len(entries), len(deltas), flush=True)
    save(ROOT/"predictions.json", out)
    save(ROOT/"timing.json", times)
    seal("predict", [ROOT/f for f in ("fit.seal.json", "predictions.json", "timing.json")])


def score():
    from . import grade
    for stage in ("design", "fit", "predict"):
        verify(stage)
    packets, _ = pool.inputs()
    entries = read(ROOT/"predictions.json")
    baseline = read(inputs.ROOT/"predictions.json",
                    read(inputs.ROOT/"predict.seal.json")[(inputs.ROOT/"predictions.json").as_posix()])
    for split in ("lme", "beam"):
        for row, old in zip(entries[split], baseline[split], strict=True):
            if row["ids"][:5] != old["cross"]:
                raise ValueError("cross baseline mismatch")
        report = grade.evaluate(split, packets[split], entries[split], model.CONTROLS)
        save(ROOT/(split+".json"), report)
        print(split, {key:value["correct"] for key,value in report["test"].items()}, flush=True)
    seal("score", [ROOT/f for f in ("predict.seal.json", "lme.json", "beam.json")] +
         [inputs.ROOT/"beam_refs.json"])


if __name__ == "__main__":
    p = ArgumentParser()
    modes = dict(fit=fit, validate=validate, predict=predict, score=score)
    p.add_argument("stage", choices=modes)
    modes[p.parse_args().stage]()
