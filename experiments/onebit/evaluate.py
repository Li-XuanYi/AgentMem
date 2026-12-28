"""Post-hoc scoring of frozen turn positions. Return aggregate metrics only."""
from itertools import product
from pathlib import Path

import numpy as np

from experiments.delivery_credit.score import _lme, _score
from experiments.exchange.native import native_recall, original
from experiments.fragment_index.data import read


PACKETS = Path(".aris/delivery38/packets.json")
BOOTSTRAP_SEED = 5300
BOOTSTRAP_DRAWS = 10_000


def compare(folds, a, b):
    """Compare macro recall, resampling paired whole conversations, never questions."""
    differences = np.array([f["methods"][a]["recall"] - f["methods"][b]["recall"]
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
    results = {m: compare(folds, m, "cross") for m in ("A", "B")}
    low, high = sorted(results.values(), key=lambda r: r["flip_p"])
    low["holm_p"] = min(1.0, 2 * low["flip_p"])
    high["holm_p"] = max(low["holm_p"], high["flip_p"])
    return results


def _validate(methods, pools, packets):
    limits = np.array([len(p["docs"]) for p in packets for _ in p["queries"]])
    for m, ids in {"pool": pools, **methods}.items():
        k = 10 if m == "pool" else 5
        if (ids.shape != (len(limits), k) or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or np.any(ids >= limits[:, None])
                or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
            raise ValueError(f"{m}: expected {k} distinct valid turn positions per question")
        # The original retrievers can select outside the ten-turn pool.
        if m in ("cross", "A", "B") and not (ids[:, :, None] == pools[:, None, :]).any(2).all():
            raise ValueError(f"{m}: prediction outside pool")


def _changes(values, base):
    return dict(correct=int(values.sum()), gain=int((values > base).sum()),
                loss=int((values < base).sum()))


def _summary(values, base, sizes):
    """The first two columns are the retrieval metric and returned UTF-8 bytes."""
    recall, before = values[:, 0], base[:, 0]
    exact, previous = recall == 1, before == 1
    result = dict(n=len(values), all=float(exact.mean()), **_changes(exact, previous))
    if sizes:
        result.update(bytes_total=int(values[:, 1].sum()), bytes_mean=float(values[:, 1].mean()))
    return result


def _locomo(methods, pools, packets):
    groups, scorer = original(), native_recall()
    n = len(pools)
    scores = {m: np.empty((n, 2)) for m in (*methods, "pool")}
    counts = np.empty(n, dtype=int)
    folds, i = [], 0
    for rows, packet in zip(groups, packets, strict=True):
        start = i
        sizes = np.array([len(t.encode("utf-8")) for t in packet["docs"]])
        if len(rows) != len(packet["queries"]) or len(rows[0][0]) != len(sizes):
            raise ValueError("LoCoMo packet alignment mismatch")
        for names, evidence, gold in rows:
            counts[i] = len(gold)
            # Repeated citations, if present, contribute according to the native scorer.
            oracle = sorted(pools[i], key=lambda j: -evidence.count(names[j]))[:5]
            for m, values in scores.items():
                ids = oracle if m == "pool" else methods[m][i]
                value = scorer(evidence, [names[j] for j in ids])
                if (value == 1) != gold.issubset(ids):
                    raise AssertionError("LoCoMo native retrieval mismatch")
                values[i] = value, sizes[ids].sum() + 4
            i += 1
        before = scores["cross"][start:i, 0] == 1
        fold = {}
        for m, values in scores.items():
            recall = values[start:i, 0]
            fold[m] = dict(recall=float(recall.mean()), **_changes(recall == 1, before))
        folds.append(dict(n=len(rows), methods=fold))

    def summarize(mask):
        base = scores["cross"][mask]
        result = {}
        for m, values in scores.items():
            selected = values[mask]
            recalls = selected[:, 0]
            result[m] = dict(micro=float(recalls.mean()),
                             recall_gain=int((recalls > base[:, 0]).sum()),
                             recall_loss=int((recalls < base[:, 0]).sum()),
                             **_summary(selected, base, m != "pool"))
        return result

    totals = summarize(slice(None))
    for m, stats in totals.items():
        stats["macro"] = float(np.mean([f["methods"][m]["recall"] for f in folds]))
    masks = {"1": counts == 1, "2": counts == 2, "3+": counts >= 3}
    return dict(methods=totals, folds=folds, primary=_primary(folds),
                strata={k: summarize(mask) for k, mask in masks.items() if mask.any()},
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS))


def _longmem(methods, pools, packets):
    rows, native = _lme(packets)
    scores = {m: np.empty((len(rows), 2)) for m in (*methods, "pool")}
    for i, row in enumerate(rows):
        for m, orders in methods.items():
            values = _score(row, orders[row.offset].tolist(), native)
            scores[m][i] = values[1], values[3]
        possible = len(row.gold) <= 5 and row.gold.issubset(pools[row.offset])
        scores["pool"][i] = int(possible), 0

    def cohort(mask):
        base = scores["cross"][mask]
        return {m: _summary(v[mask], base, m != "pool") for m, v in scores.items()}

    return dict(test=cohort([row.test for row in rows]), official=cohort(slice(None)))


def evaluate(source: dict[str, np.ndarray], target: dict[str, np.ndarray], packets: list,
             pools: np.ndarray, target_pools: np.ndarray) -> dict:
    """Score every method against cross. 'pool' denotes the feasible top-five oracle."""
    if source.keys() != target.keys() or "pool" in source or not {"cross", "A", "B"} <= source.keys():
        raise ValueError("Expected matching method sets including cross, A and B")
    train = read(PACKETS)["train"]
    if len(train) != 10 or len(pools) != 1527 or len(target_pools) != 500:
        raise ValueError("Unexpected cohort sizes")
    _validate(source, pools, train)
    _validate(target, target_pools, packets)
    return dict(locomo=_locomo(source, pools, train), lme=_longmem(target, target_pools, packets))
