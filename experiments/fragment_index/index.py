"""Index construction and query logic. No labels, dates or cross-query statistics."""
from hashlib import blake2b
import re

import numpy as np

from .data import blocks, views


DIM = 384
BYTES = 4 * DIM
HEADER = 512
LEX_BITS = DIM * 8


def words(text):
    return set(re.findall("[a-z0-9]+", text.lower()))


def positions(word):
    a, b = np.frombuffer(blake2b(word.encode(), digest_size=8).digest(), dtype="<u4")
    return int(a) % LEX_BITS, int(b) % LEX_BITS


def bloom(vocabulary):
    bits = np.zeros(LEX_BITS, dtype=np.uint8)
    for word in vocabulary:
        i, j = positions(word)
        bits[i] = bits[j] = 1
    return np.packbits(bits, bitorder="little")


def presence(tables, terms):
    if not terms:
        return np.empty((len(tables), 0), bool)
    idx = np.array([positions(word) for word in terms])
    hit = (tables[:, idx // 8] >> (idx % 8)) & 1
    return np.all(hit, axis=-1)


def lexical(hit):
    weights = np.log((1. + len(hit)) / (1. + hit.sum(axis=0)))
    if weights.sum() == 0.:
        return np.zeros(len(hit))
    return hit @ (weights / weights.sum())


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms > 0., norms, 1.)


def quantize(x):
    scale = np.abs(x).max(axis=-1, keepdims=True)
    return np.rint(x / np.where(scale > 0., scale, 1.) * 127).astype(np.int8)


def boundaries(x):
    """Each row contains the means before and after a candidate split."""
    if len(x) == 1:
        return np.stack([x, x], axis=1)
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    # Means and sums have identical directions. Only directions are stored.
    return np.stack([cs[:-1], cs[-1] - cs[:-1]], axis=1).astype(np.float32)


def extremes(x):
    i, j = np.unravel_index(np.argmin(x @ x.T), (len(x), len(x)))
    return x[[i, j]]


def cluster(x, seeds):
    centers = seeds.copy()
    for _ in range(20):
        assignment = np.argmax(x @ centers.T, axis=1).astype(bool)
        if not assignment.any() or assignment.all():
            break
        updated = unit(np.stack([x[~assignment].mean(axis=0), x[assignment].mean(axis=0)]))
        if np.array_equal(centers, updated):
            break
        centers = updated
    return centers


def pack(g, local, table):
    value = quantize(np.vstack([g, local])).tobytes() + table.tobytes()
    if len(value) != BYTES:
        raise ValueError("index exceeds or underfills its fixed-size slot")
    return value


def unpack(records):
    rows = np.frombuffer(b"".join(records), np.uint8).reshape(len(records), BYTES)
    dense = rows[:, :3 * DIM].view(np.int8).reshape(len(rows), 3, DIM)
    return unit(dense.astype(np.float32)), rows[:, 3 * DIM:]


def encode_document(turns, lookup, models):
    from . import credit, probe
    chunks = blocks(turns)
    reps = np.array([[lookup(a) for a in views(c)] for c in chunks], np.float32)
    x, odd, even = reps.transpose(1, 0, 2)
    g = unit(x.mean(axis=0))
    vocabulary = words(" ".join(turns))
    table = bloom(vocabulary)
    all_cuts = boundaries(x)
    far = extremes(x)
    options = dict(half=all_cuts[max(1, len(x)//2)-1], first_last=x[[0, -1]],
                   cluster=cluster(x, far), farthest=far)
    trial = probe.directions(chunks, x, odd, even, separate=True)
    # For a singleton on each side, a scalar weight cannot change direction.
    options.update(trial if len(x) > 2 else dict.fromkeys(trial, options["half"]))
    chosen = credit.select(models, credit.features(chunks, x))
    for name, index in chosen.items():
        options[name] = all_cuts[index]
    packed = {key: pack(g, pair, table) for key, pair in options.items()}
    return packed


def channel_scores(dense, query):
    dot = np.einsum("ncd,d->nc", dense, query, optimize=False)
    return dot[:, 0], dot[:, 1:].max(axis=1)


def mix(global_score, peak, lex):
    return .4 * global_score + .4 * peak + .2 * lex


def ranking(scores):
    return np.argsort(-np.asarray(scores), kind="stable")


def rrf(*channels):
    return sum(1. / (61. + ranking(scores).argsort()) for scores in channels)


def lookup_scores(records, query, terms, controls=False):
    # This is the only read path of each bounded candidate, including its vocabulary.
    dense, tables = unpack(records)
    hits = presence(tables, terms)
    lex = lexical(hits)
    g, peak = channel_scores(dense, query)
    result = {"mixed": mix(g, peak, lex)}
    if controls:
        result.update(mean=g, bloom=lex, peak=peak, no_lexical=(g + peak)/2,
                      no_local=(2*g + lex)/3, rrf=rrf(g, peak, lex))
    return result


def unrestricted(references, query, terms):
    chunks, global_means, dictionaries, _ = zip(*references)
    hit = np.array([[w in vocab for w in terms] for vocab in dictionaries], bool)
    lex = lexical(hit)
    g = np.asarray(global_means) @ query
    peak = np.asarray([(x @ query).max() for x in chunks])
    return dict(mean_float=g, full_max=peak, full_mix=mix(g, peak, lex),
                exact_lexical=lex), hit


def alternatives(docs, questions, lookup):
    """Use the actual bytes and same channel computation for every proposed cut.

    The distinct cuts of one session share one lexical table, so they must not
    be counted as separate documents when measuring term frequency.
    """
    from .credit import features
    chunks = [blocks(turns) for turns in docs]
    x = [np.stack([lookup(c) for c in cs]) for cs in chunks]
    design = [features(cs, vec) for cs, vec in zip(chunks, x)]
    records, starts = [], []
    for turns, vec in zip(docs, x):
        starts.append(len(records))
        g = unit(vec.mean(axis=0))
        table = bloom(words(" ".join(turns)))
        records.extend(pack(g, pair, table) for pair in boundaries(vec))
    dense, tables = unpack(records)
    by_doc = tables[starts]
    width = np.diff([*starts, len(records)])
    scores = []
    for question in questions:
        lex = lexical(presence(by_doc, sorted(words(question))))
        g, peak = channel_scores(dense, lookup(question))
        scores.append(mix(g, peak, np.repeat(lex, width)))
    return design, np.split(np.stack(scores), starts[1:], axis=1)


def training_inputs(docs, qa, lookup):
    """Only training labels reach the credit assignment step."""
    design, scores = alternatives(docs, [q for q, _ in qa], lookup)
    truth = np.array([[i in relevant for i in range(len(docs))] for _, relevant in qa])
    return dict(X=design, S=scores, Y=truth)


def references(docs, lookup):
    """Unrestricted baselines and post-prediction diagnostics only."""
    out = []
    for turns in docs:
        x = np.stack([lookup(c) for c in blocks(turns)])
        text = " ".join(turns)
        out.append((x, unit(x.mean(axis=0)), words(text), len(text.encode())))
    return out
