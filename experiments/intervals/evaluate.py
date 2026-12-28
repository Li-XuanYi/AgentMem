"""Post-hoc LoCoMo scoring of frozen five-turn reads and their actual stores."""
from itertools import product

import numpy as np

from experiments.exchange import native


BOOTSTRAP_SEED = 5400
BOOTSTRAP_DRAWS = 10_000


def compare(folds, a, b):
    """Test the macro all-evidence difference, pairing whole conversations."""
    differences = np.array([f["methods"][a]["all"] - f["methods"][b]["all"]
                            for f in folds])
    signs = np.array(list(product((-1, 1), repeat=len(folds))))
    p = np.mean(np.abs(signs @ differences) >= abs(differences.sum()) - 1e-12)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.choice(differences, size=(BOOTSTRAP_DRAWS, len(folds)))
    ci = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
    wins = int((differences > 1e-12).sum())
    losses = int((differences < -1e-12).sum())
    return dict(delta=float(differences.mean()), wins=wins, losses=losses,
                ties=len(folds) - wins - losses, flip_p=float(p), ci95=ci.tolist())


def _primary(folds):
    results = {m: compare(folds, m, "cite") for m in ("A", "C")}
    low, high = sorted(results.values(), key=lambda r: r["flip_p"])
    low["holm_p"] = min(1.0, 2 * low["flip_p"])
    high["holm_p"] = max(low["holm_p"], high["flip_p"])
    return results


def _positions(ids, limit, where):
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
            or not 0 <= i < limit for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError(f"{where}: expected distinct valid turn positions")
    return set(ids)


def _validate(predictions, stores, groups):
    if predictions.keys() != stores.keys() or not {"cite", "A", "C"} <= predictions.keys():
        raise ValueError("Expected matching methods including cite, A and C")
    n = sum(map(len, groups))
    if len(groups) != 10 or n != 1527 or not all(groups):
        raise ValueError("Unexpected LoCoMo cohort")
    retained = {m: [] for m in predictions}
    for m, choices in predictions.items():
        if len(choices) != n or len(stores[m]) != len(groups):
            raise ValueError(f"{m}: unexpected prediction or store count")
        start = 0
        for k, rows in enumerate(groups):
            limit = len(rows[0][0])
            store = _positions(stores[m][k], limit, f"{m} store {k}")
            retained[m].append(store)
            for i in range(start, start + len(rows)):
                ids = _positions(choices[i], limit, f"{m} prediction {i}")
                if len(ids) != 5 or not ids <= store:
                    raise ValueError(f"{m} prediction {i}: expected five turns from store {k}")
            start += len(rows)
    return retained


def _fold(rows, choices, stores, scorer):
    scores, methods = {}, {}
    for m, predictions in choices.items():
        recall = np.empty(len(rows))
        not_stored = not_read = over5 = 0
        for i, (ids, (names, evidence, gold)) in enumerate(zip(predictions, rows, strict=True)):
            # Repeated citations count as supplied to the author scorer. Only
            # distinct evidence turns consume slots in the five-turn read.
            recall[i] = scorer(evidence, [names[j] for j in ids])
            if (recall[i] == 1) != gold.issubset(ids):
                raise AssertionError("LoCoMo native retrieval mismatch")
            if len(gold) > 5:
                over5 += 1
            elif not gold <= stores[m]:
                not_stored += 1
            elif recall[i] != 1:
                not_read += 1
        scores[m] = recall == 1
        methods[m] = dict(all=float(scores[m].mean()), recall=float(recall.mean()),
                          correct=int(scores[m].sum()), retained=len(stores[m]),
                          not_stored=not_stored, not_read=not_read, over5=over5)
    for m, exact in scores.items():
        methods[m].update(gain=int((exact > scores["cite"]).sum()),
                          loss=int((exact < scores["cite"]).sum()))
    return dict(n=len(rows), methods=methods)


def evaluate(predictions: dict[str, list[list[int]]],
             stores: dict[str, list[list[int]]]) -> dict:
    """Use native question order and conversation-local, zero-based turn IDs."""
    groups = native.original()
    retained = _validate(predictions, stores, groups)
    scorer = native.native_recall()
    folds, n = [], 0
    for k, rows in enumerate(groups):
        choices = {m: ids[n:n + len(rows)] for m, ids in predictions.items()}
        saved = {m: store[k] for m, store in retained.items()}
        folds.append(_fold(rows, choices, saved, scorer))
        n += len(rows)

    totals = {}
    for m in predictions:
        stats = [f["methods"][m] for f in folds]
        counts = {key: sum(s[key] for s in stats)
                  for key in ("correct", "gain", "loss", "not_stored", "not_read", "over5")}
        totals[m] = dict(n=n, **counts, macro_all=float(np.mean([s["all"] for s in stats])),
                         macro_recall=float(np.mean([s["recall"] for s in stats])),
                         micro_all=counts["correct"] / n,
                         micro_recall=sum(f["n"] * f["methods"][m]["recall"] for f in folds) / n)
    return dict(n=n, methods=totals, folds=folds, primary=_primary(folds),
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS))
