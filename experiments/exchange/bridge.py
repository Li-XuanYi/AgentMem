"""J2 question coverage, residual term links and matched partner controls."""
from collections import Counter
from functools import lru_cache

import numpy as np

from experiments.fragment_index.index import unit, words


@lru_cache(maxsize=1)
def _packet(docs):
    """Reuse only text-derived counts across questions on the same packet."""
    vocab = [words(doc) for doc in docs]
    df = Counter(term for row in vocab for term in row)
    return vocab, df


def _matches(coverage, lengths, z):
    """Match each of ranks 1..12 to ranks 13..50, preserving rank on ties."""
    features = np.column_stack((coverage, np.log(np.maximum(lengths, 1)), z))
    scale = features.std(axis=0)
    # Centering cancels in the difference of two standardized rows.
    delta = features[:12, None] - features[None, 12:]
    distance = np.linalg.norm(delta / np.where(scale > 0, scale, 1), axis=2)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :9]
    chosen = nearest[:, :3]
    sampled = np.array([np.random.default_rng(17 + j).choice(row, 3, replace=False)
                        for j, row in enumerate(nearest)])
    return chosen, sampled, np.take_along_axis(distance, chosen, axis=1)


def build(docs, q, ids, z):
    """Use 50 ranked rows. Link matrices index candidates by row, partners by column."""
    ids, z = np.asarray(ids), np.asarray(z, dtype=float)
    if ids.shape != (50,) or z.shape != (50,):
        raise ValueError("expected 50 ranked packet indices and 50 logits")
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(docs):
        raise ValueError("invalid packet indices")

    vocab, df = _packet(tuple(docs))
    rows = [vocab[i] for i in ids]
    query = words(q)
    terms = sorted(query)

    def idf(tokens):
        return np.log((1 + len(docs)) / (1 + np.array([df[t] for t in tokens])))

    weights = idf(terms)
    hits = np.array([[t in row for t in terms] for row in rows], dtype=bool)
    coverage = hits @ (weights / weights.sum()) if weights.sum() else np.zeros(50)
    lengths = [len(docs[i].encode("utf-8")) for i in ids]
    chosen, sampled, distance = _matches(coverage, lengths, z)

    # Binary presence times packet IDF. Remove question terms before normalization.
    residual = set.union(*rows) - query
    index = {t: j for j, t in enumerate(sorted(residual))}
    vectors = np.zeros((len(rows), len(index)))
    for i, row in enumerate(rows):
        vectors[i, [index[t] for t in row - query]] = 1
    vectors = unit(vectors * idf(index))
    links = vectors[:12] @ vectors.T
    pool = links[:, 12:]
    return dict(qhit=hits[:12], idf=weights, link=links[:, :12],
                control=pool[:, chosen].mean(axis=2),
                random_control=pool[:, sampled].mean(axis=2),
                shuffle=pool[:, :12], distance=distance)
