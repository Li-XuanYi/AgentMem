"""Label-aware diagnostics only after evaluating the frozen prediction files."""
from collections import Counter, defaultdict
import ast
from functools import lru_cache
import numpy as np

from experiments.fragment_index.data import read, save, SOURCE, HASH
from . import actions, capped, depth, pool, run, score
from .inputs import ROOT, locomo, queries
from .receipt import observe


def norm(t):
    return " ".join(t.casefold().split())


def describe(rows):
    x = np.asarray(rows)
    return {"n":len(x), "mean":float(x.mean()), "median":float(np.median(x)),
            "p95":float(np.quantile(x, .95)), "max":int(x.max()), "sum":int(x.sum())}


@lru_cache(maxsize=8192)
def transcript(gold, variant):
    """Memoize exact simulation for audit speed. Account each query independently."""
    cap = capped.Caps(50, 5, 2)
    truth = frozenset(i+1 if i >= 0 else 51 for i in gold)
    expected, first = cap.tags(truth)
    counts = [0]*50
    calls = 0
    def ask(front, size):
        nonlocal calls
        calls += 1
        indices = cap.prefix(front, size)
        for i in indices:
            counts[i-1] += 1
        return truth.issubset(indices)
    if isinstance(variant, int):
        def probe(move, length):
            if length > variant:
                raise AssertionError("probe exceeded its limit")
            return ask(tuple(i+1 for i in move), length)
        mark = depth.recover(50, 5, 2, variant, probe)
        actual = None if mark is None else tuple(i+1 for i in mark)
        if actual != expected or calls > depth.bounds(50, 5, 2, variant).upper:
            raise AssertionError("depth-bounded recovery mismatch")
    else:
        if variant == "rank_5":
            actual = cap.recover_rank(ask)
        elif variant == "top_5":
            actual = cap.recover_top(ask)
        else:
            actual = cap.recover_long(ask, rank=variant=="rank_50")
        if actual != (first if variant.startswith("rank") else expected):
            raise AssertionError("capped recovery mismatch")
    return calls, sum(counts), np.array(counts)


def probe_data(gold, costs, histories):
    if len(costs) != 50:
        raise ValueError("expected a full fifty-record pool")
    for variant in (5,8,16,32,46,47,50,"top_5","rank_5","top_50","rank_50"):
        calls, total, counts = transcript(tuple(sorted(set(gold))), variant)
        histories[str(variant)].append((calls, total, int(counts@costs)-calls))


def original_bm25():
    """Execute only the author's flat-bm25 branch. Digest checked in score._authors."""
    from rank_bm25 import BM25Okapi
    tree = ast.parse(score.RUNNER.read_bytes())
    node, = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
             and f.name=="run_flat_retrieval"]
    node.body = [node.body[0]]
    node.body[0].orelse = []
    scope = dict(np=np, BM25Okapi=BM25Okapi)
    exec(compile(ast.Module([node], type_ignores=[]), str(score.RUNNER), "exec"), scope)
    return lambda docs, q:scope["run_flat_retrieval"](None, q, "flat-bm25", docs)


def support(name, packets):
    if name == "train":
        return dict(enumerate(locomo(read(SOURCE, HASH[SOURCE]))[1]))
    rows = score._lme(packets)[0] if name == "lme" else score._beam(packets)
    return {r.offset:sorted(r.gold) for r in rows if r.test}


def domain(name, packets, train):
    labels = support(name, packets)
    hist = defaultdict(list)
    meters, size, totals = Counter(), defaultdict(Counter), Counter()
    qset, gold_texts, docs = train
    if name == "lme":
        raw = original_bm25()
    for i, ((_, _, q, packet), (ids, record, refs)) in enumerate(
            zip(queries({name:packets}), run.encoded(name), strict=True)):
        if name=="lme":
            if raw(packet["docs"], q)[:5].tolist() != refs["bm25"]:
                raise AssertionError("author BM25 mismatch")
            meters["bm25_verified"] += 1
        if i not in labels:
            continue
        g = labels[i]
        evidence = {norm(packet["docs"][j]) for j in g}
        if name == "train":
            qset.add(norm(q))
            gold_texts.update(evidence)
        else:
            meters["same_question"] += int(norm(q) in qset)
            meters["evidence_matches_training_evidence"] += int(bool(evidence & gold_texts))
            meters["evidence_matches_training_text"] += int(bool(evidence & docs))
        positions = run.labels(ids, g)
        marker, stats = observe(len(ids), positions)
        costs = record[-1]
        first, y = actions.responses(len(ids), marker, costs)
        rank2, teacher = actions.responses(len(ids), positions, costs)
        if not np.array_equal(first, rank2) or not np.array_equal(y, teacher):
            raise AssertionError("teacher verification failed")
        opportunity = actions.opportunity(first, y, len(ids))
        totals.update(opportunity)
        size[str(len(g))].update(opportunity)
        meters.update(stats)
        probe_data(positions, costs, hist)
    return dict(audit=dict(meters), totals=dict(totals), by_size={k:dict(v) for k,v in size.items()},
                probes={key:{field:describe(seq) for field,seq in
                         zip(("calls","records","bytes"), zip(*data), strict=True)}
                        for key,data in hist.items()})


def main():
    for step in ("fit", "predict", "score"):
        run.verify(step)
    data, _ = pool.inputs()
    state = (set(), set(), {norm(s) for g in data["train"] for s in g["docs"]})
    result = {}
    for name in ("train", "lme", "beam"):
        result[name] = domain(name, data[name], state)
        print(name, result[name]["totals"], flush=True)
    result["depth_bounds"] = {str(k):depth.bounds(50, 5, 2, k)._asdict() for k in range(5,51)}
    save(ROOT/"audit.json", result)


if __name__ == "__main__":
    main()
