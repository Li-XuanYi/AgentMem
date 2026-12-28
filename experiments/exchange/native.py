"""Post-hoc audit: leave one whole source conversation out, including all controls."""
import ast
from itertools import product
from pathlib import Path
import re

import numpy as np

from experiments.fragment_index.data import SOURCE, HASH, read, save
from experiments.fragment_index.run import checksum
from . import design, model

EVALUATOR = Path(".aris/lme-prep/locomo_eval.py")
PIN = "8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd"
UPSTREAM = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
ROOT = design.ROOT


def native_recall():
    """Run the pinned evidence recall branch verbatim, without the answer F1 branch."""
    if checksum(EVALUATOR) != PIN:
        raise ValueError("unexpected evaluator")
    tree = ast.parse(EVALUATOR.read_bytes())
    fn, = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "eval_question_answering"]
    loop, = [x for x in fn.body if isinstance(x, ast.For)]
    branch, = [x for x in loop.body if isinstance(x, ast.If) and "_context" in ast.unparse(x.test)]
    scope = {}
    code = ast.Module([branch], type_ignores=[])
    exec_code = compile(code, str(EVALUATOR), "exec")

    def recall(evidence, context):
        if not evidence or not context or context[0].startswith("S"):
            raise ValueError("need nonempty turn IDs")
        out = []
        scope.update(line={"evidence":evidence, "prediction_context":context},
                     all_recall=out, eval_key="prediction")
        exec(exec_code, scope)
        return out[0]
    return recall


def original():
    out = []
    for row in read(SOURCE, HASH[SOURCE]):
        conv = row["conversation"]
        sessions = sorted([s for s in conv if re.fullmatch(r"session_\d+", s)],
                          key=lambda s: int(s.split("_")[1]))
        names = [event["dia_id"] for session in sessions for event in conv[session]]
        loc = {name: i for i, name in enumerate(names)}
        out.append([(names, q["evidence"], {loc[x] for x in q["evidence"]})
                    for q in row["qa"] if int(q["category"]) != 5 and q.get("evidence")
                    and all(x in loc for x in q["evidence"])])
    return out


def outcomes(ids, rows, scorer):
    exact, partial = [], []
    for order, (names, evidence, pos) in zip(ids, rows, strict=True):
        def result(choice):
            value = scorer(evidence, [names[x] for x in choice])
            if (value == 1) != pos.issubset(choice):
                raise AssertionError("question or author retrieval mismatch")
            return value
        one = [result(order[:5])]
        for slot, incoming in product((3,4), range(5,12)):
            choice = order[:5].copy()
            choice[slot] = order[incoming]
            one.append(result(choice))
        exact.append([int(v == 1) for v in one])
        partial.append(one)
    return np.array(exact), np.array(partial)


def validation():
    design.verify("design")
    design.verify("fit")
    d = design.load("train")
    model.labels(d)
    folds, held, predict = [], original(), {}
    scorer = native_recall()
    for packet, rows in enumerate(held):
        test = d["group"] == packet
        params, _ = model.train(d, mask=~test)
        deltas = model.predict(params, d, mask=test)
        idx = np.arange(len(rows))
        exact, partial = outcomes(d["ids"][test], rows, scorer)
        before = exact[:, 0]
        actions = {"cross": np.zeros(len(rows), dtype=int)}
        for m, delta in deltas.items():
            flat = delta.reshape(len(idx), 14)
            actions[m] = (flat.argmax(axis=1)+1)*(flat.max(axis=1)>0)
        metrics = {}
        for m, a in actions.items():
            after = exact[idx, a]
            metrics[m] = dict(correct=int(after.sum()), selected=int((a>0).sum()),
                              gain=int((after>before).sum()), loss=int((after<before).sum()),
                              recall_sum=float(partial[idx, a].sum()))
        fold = dict(n=len(rows), metrics=metrics)
        cache = read(ROOT/"validation.json")["folds"][packet]
        assert cache["n"] == fold["n"] and cache["cross"] == metrics["cross"]["correct"]
        for m in model.FOLDS:
            assert all(metrics[m][k] == v for k,v in cache[m].items())
        folds.append(fold)
        # Save all proposals locally for follow-up diagnostics, no labels or text.
        predict[str(packet)] = {m: delta.tolist() for m, delta in deltas.items()}
        print("independent action replay", packet+1, "of", len(held), flush=True)
    save(ROOT/"held.json", predict)
    return folds


def compare(folds, a, b, metric):
    n = sum(f["n"] for f in folds)
    key = "correct" if metric == "exact" else "recall_sum"
    totals = np.array([f["metrics"][a][key]-f["metrics"][b][key] for f in folds])
    signs = np.array(list(product((-1,1), repeat=len(folds))))
    gain, loss = int((totals > 1e-10).sum()), int((totals < -1e-10).sum())
    return dict(delta=float(totals.sum()/n), wins=gain, losses=loss, ties=len(folds)-gain-loss,
                flip_p=float((np.abs(signs @ totals) >= abs(totals.sum())-1e-10).mean()))


def main():
    folds = validation()
    n = sum(f["n"] for f in folds)
    methods = folds[0]["metrics"].keys()
    summary = {}
    for m in methods:
        stats = {k: sum(f["metrics"][m][k] for f in folds) for k in ("selected","gain","loss","correct")}
        stats["recall"] = sum(f["metrics"][m]["recall_sum"] for f in folds)/n
        summary[m] = stats
    pairs = {m:{b:{metric:compare(folds,m,b,metric) for metric in ("exact","partial")}
                  for b in methods if b != m} for m in model.CONTROLS}
    report = dict(n=n, folds=len(folds), evaluations=15*n, upstream=UPSTREAM, sha256=PIN,
                  totals=summary, pairs=pairs)
    save(ROOT/"native.json", report)
    design.seal("native", [Path(__file__), EVALUATOR, ROOT/"held.json", ROOT/"native.json",
                           ROOT/"validation.json", ROOT/"fit.seal.json"])
    print({m:(v["correct"],round(v["recall"],4)) for m,v in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
