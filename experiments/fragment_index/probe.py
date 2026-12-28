"""Session-local W1 writer and its weight controls. See PROBE.md."""

import re
from collections import Counter
from hashlib import blake2b
from math import fsum, log1p

import numpy as np


_WIDTH = 384
_NAMES = ("w1", "w1_uniform", "w1_semantic", "w1_lexical", "w1_shuffle", "w1_matched")
_WORD = re.compile(r"[a-z0-9]+")
_EPS = 1e-12


def _lexical_features(chunks):
    """Use segment presence for coverage and token counts for matching."""
    term_counts = Counter()
    segment_counts = Counter()
    views = []
    features = np.empty((len(chunks), 2))
    for i, chunk in enumerate(chunks):
        parts = chunk.split()
        features[i, 0] = log1p(len(parts))
        pair = []
        for offset in (0, 1):
            words = _WORD.findall(" ".join(parts[offset::2]).lower())
            term_counts.update(words)
            pair.append(set(words))
        views.append(pair)
        segment_counts.update(pair[0] | pair[1])

    gap = np.zeros((len(chunks), 2))
    for i, pair in enumerate(views):
        for h, words in enumerate(pair):
            if words:
                gap[i, h] = sum(segment_counts[t] == 1 for t in words) / len(words)
        terms = pair[0] | pair[1]
        features[i, 1] = fsum(log1p(term_counts[t]) for t in terms) / max(len(terms), 1)
    return gap, features


def _permutations(chunks, features):
    """Return one unrestricted cycle and a permutation of close pairs/triples."""
    digest = blake2b(digest_size=8)
    for chunk in chunks:
        data = chunk.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    seed = int.from_bytes(digest.digest(), "little")
    n = len(chunks)
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    shuffle = np.empty_like(order)
    shuffle[order] = np.roll(order, -1)

    distance = np.abs(features[:, None] - features[None, :]).sum(axis=-1)
    rows, cols = np.triu_indices(n, 1)
    rows, cols = order[rows], order[cols]
    matched = np.full_like(order, -1)
    pairs = []
    for edge in np.argsort(distance[rows, cols], kind="stable"):
        i, j = rows[edge], cols[edge]
        if matched[i] == -1 and matched[j] == -1:
            matched[i], matched[j] = j, i
            pairs.append((i, j))
            if len(pairs) == n // 2:
                break

    if n % 2:
        k = np.flatnonzero(matched == -1)[0]

        def insertion_cost(pair):
            i, j = pair
            return distance[i, k] + distance[k, j] - distance[i, j]

        i, j = min(pairs, key=insertion_cost)
        matched[i], matched[k] = k, j
    return shuffle, matched


def _normalize(rows):
    # Extra columns, when present, are projections of the same unscaled vector.
    norm = np.linalg.norm(rows[..., :_WIDTH], axis=-1, keepdims=True)
    return np.divide(rows, norm, out=np.zeros_like(rows), where=norm > _EPS)


def _prefixes(rows, weights):
    """Accumulate every prefix for all six writers, without subtracting sums."""
    sums = np.cumsum(weights[..., None] * rows, axis=1)
    group, cut = np.nonzero(np.cumsum(weights, axis=1) == 0)
    if group.size:
        sums[group, cut] = np.cumsum(rows, axis=0)[cut]
    return _normalize(sums)


def directions(chunks, x, odd, even, *, separate=False) -> dict[str, np.ndarray]:
    """Turn one ordered session and three [n,384] unit matrices into local pairs."""
    n = len(chunks)
    matrices = [np.asarray(a, dtype=np.float64) for a in (x, odd, even)]
    if not n or any(a.shape != (n, _WIDTH) for a in matrices):
        raise ValueError("expected nonempty chunks and three [len(chunks),384] matrices")
    if not all(np.isfinite(a).all() for a in matrices):
        raise ValueError("vectors must be finite")
    x, odd, even = matrices
    if n == 1:
        pair = np.repeat(_normalize(x), 2, axis=0).astype(np.float32)
        names = _NAMES + ("w1_cut_only", "w1_weight_only") if separate else _NAMES
        return {name: pair.copy() for name in names}

    probes = np.stack((odd, even), axis=1)
    global_score = np.einsum("ihd,d->ih", probes, _normalize(x.sum(axis=0)))
    semantic = 1.0 - np.clip(global_score, -1.0, 1.0)
    lexical, features = _lexical_features(chunks)
    joint = (semantic * lexical).mean(axis=1)
    shuffle, matched = _permutations(chunks, features)
    weights = np.stack((joint, np.ones(n), semantic.mean(axis=1), lexical.mean(axis=1),
                        joint[shuffle], joint[matched]))

    # Compute each segment-probe dot product once. By linearity its weighted
    # prefix/suffix sum divided by the vector norm is the candidate cosine.
    dots = np.einsum("id,jhd->ijh", x, probes)
    rows = np.concatenate((x, dots.reshape(n, -1)), axis=1)
    left = _prefixes(rows[:-1], weights[:, :-1])
    right = _prefixes(rows[:0:-1], weights[:, :0:-1])[:, ::-1]
    scores = np.maximum(left[..., _WIDTH:], right[..., _WIDTH:])
    gains = scores.reshape(len(_NAMES), n - 1, n, 2) - global_score
    objective = np.einsum("mbi,mi->mb", gains.min(axis=-1), weights)
    tied = objective >= objective.max(axis=1, keepdims=True) - _EPS
    imbalance = np.abs(2 * np.arange(1, n) - n)
    best = np.where(tied, imbalance, n).argmin(axis=1)
    result = {
        name: np.stack((left[i, b, :_WIDTH], right[i, b, :_WIDTH])).astype(np.float32)
        for i, (name, b) in enumerate(zip(_NAMES, best))
    }
    if separate:
        # Change the cut alone, or change the aggregation at the fixed midpoint.
        pairs = (("w1_cut_only", 1, best[0]), ("w1_weight_only", 0, n//2 - 1))
        for name, i, b in pairs:
            result[name] = np.stack((left[i, b, :_WIDTH], right[i, b, :_WIDTH])).astype(np.float32)
    return result
