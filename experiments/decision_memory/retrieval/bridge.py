"""M2. Compute an index from raw user text and dates, with no query argument."""
from collections import Counter
import re
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EDGE = np.dtype([("to", "<u2"), ("strength", "<f4")])
SLOTS = 16
POOL = 20
MISSING = 65535


def pair_features(docs, dates):
    """Each edge uses only its two endpoints. Batch construction is equivalent
    to updating both endpoint heaps on insertion of the newer document."""
    vocab, rows, cols = {}, [], []
    for i, doc in enumerate(docs):
        for token in sorted(set(re.findall(r"[a-z]+|\d+", doc.lower())) - ENGLISH_STOP_WORDS):
            rows.append(i)
            cols.append(vocab.setdefault(token, len(vocab)))
    matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(docs), len(vocab)))
    count = (matrix @ matrix.T).toarray()
    sizes = np.maximum(1., np.diag(count))
    np.fill_diagonal(count, 0.)
    cosine = count / np.sqrt(np.outer(sizes, sizes))
    # Some sessions on the same day are stored in reverse time order.
    times = np.array(dates)
    direction = (times[None, :] > times[:, None]).astype(float)
    return np.stack([cosine, count / sizes[:, None], count / sizes[None, :],
                     direction - direction.T], axis=2)


def train(examples, rrf, fit):
    """Remove first correct anchor. Supervise only residuals still missing."""
    x, y = [], []
    stats = Counter()
    for ex in examples:
        order = np.argsort(rrf[ex.qid])[::-1][:POOL].tolist()
        gold = ex.relevant()
        hits = [i for i in order[:5] if i in gold]
        stats["first_hit_queries"] += bool(hits)
        if not hits:
            continue
        anchor = hits[0]
        remaining = [i for i in order if i != anchor]
        missing = gold - {anchor} - set(remaining[:5])
        stats["removals"] += 1
        stats["missing_after_removal"] += len(missing)
        if not missing.intersection(remaining):
            continue
        stats["train_queries"] += 1
        pairs = pair_features(ex.docs, ex.dates)
        for j in remaining:
            if j in missing or j not in gold:
                x.append(pairs[anchor, j])
                y.append(int(j in missing))
    stats["positive_pairs"] = sum(y)
    stats["negative_pairs"] = len(y) - sum(y)
    if len(set(y)) != 2:
        return None, dict(stats)
    reg = fit(max_iter=500, class_weight="balanced", random_state=17).fit(x, y)
    return [*reg.coef_[0].tolist(), float(reg.intercept_[0])], dict(stats)


def pack(scores):
    n = len(scores)
    if n >= MISSING:
        raise ValueError("16-bit addresses exhausted")
    graph = np.zeros((n, SLOTS), dtype=EDGE)
    graph["to"] = MISSING
    for i, row in enumerate(scores):
        order = np.argsort(-row, kind="stable")[:SLOTS]
        good = order[row[order] > 0]
        graph["to"][i, :len(good)] = good
        graph["strength"][i, :len(good)] = row[good]
    return graph


def write(docs, dates, model):
    pairs = pair_features(docs, dates)
    cosine = pairs[:, :, 0]
    if model is None:
        direct = np.zeros_like(cosine)
    else:
        probability = expit(pairs @ model[:4] + model[4])
        direct = np.where(cosine > 0., probability, 0.)
    # One fair coin per unordered pair, same swap in each direction.
    coins = np.zeros_like(direct, dtype=bool)
    rng = np.random.default_rng(43)
    for hi in range(1, len(docs)):
        coins[hi, :hi] = rng.random(hi) < .5
    shuffled = np.where(coins | coins.T, direct.T, direct)
    return {"M2": pack(direct), "symmetric": pack((direct + direct.T) / 2),
            "shuffled": pack(shuffled), "cooccurrence": pack(cosine)}


def promote(graph, pool, relevance, seeds=5):
    """One hop, at most 5 * 16 slots. Never add a new candidate to the pool."""
    initial = pool[:5].copy()
    strength = np.zeros(len(graph))
    for seed in initial[:seeds]:
        slots = graph[seed]
        ids = slots["to"]
        keep = ids != MISSING
        strength[ids[keep]] = np.maximum(strength[ids[keep]], slots["strength"][keep])
    candidates = pool[5:]
    if candidates:
        dest = max(candidates, key=lambda j: strength[j] * relevance[j])
        if strength[dest] > 0:
            initial[-1] = dest
    return initial


def mmr(graph, pool, relevance):
    selected, remaining = [], pool.copy()
    redundancy = np.zeros(len(graph))
    while remaining and len(selected) < 5:
        i = max(remaining, key=lambda j: .7 * relevance[j] - .3 * redundancy[j])
        selected.append(i)
        remaining.remove(i)
        slots = graph[i]
        ids = slots["to"]
        keep = ids != MISSING
        redundancy[ids[keep]] = np.maximum(redundancy[ids[keep]], slots["strength"][keep])
    return selected


def retrieve(graphs, rrf):
    pool = np.argsort(rrf)[::-1][:POOL].tolist()
    relevance = rrf / rrf.max()
    ranks = {name: promote(graph, pool, relevance) for name, graph in graphs.items()}
    cosine = graphs["cooccurrence"]
    ranks["two_stage"] = promote(cosine, pool, relevance, seeds=1)
    ranks["mmr"] = mmr(cosine, pool, relevance)
    return ranks
