"""M1: learn global priorities for a small fixed-width session index."""
from collections import Counter
from hashlib import blake2b
import re
import numpy as np


LEXICON = {
    "weekday": "monday tuesday wednesday thursday friday saturday sunday",
    "month": "january february march april may june july august september october november december",
    "daypart": "morning afternoon evening night",
    "sibling": "brother sister",
    "parent": "mother father",
    "child": "son daughter",
    "spouse": "husband wife",
    "age": "older younger",
    "direction": "east west north south",
    "transport": "train plane bus car bicycle",
}
WORD = re.compile(r"[a-z]+|\d+")
CORE = 28
WIDTH = 32
DTYPE = np.dtype([("length", "<u4"), ("words", "<u8", WIDTH)])


def fingerprint(word):
    return int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "little") or 1


ATTR = {fingerprint(word): group for group, words in LEXICON.items() for word in words.split()}
GROUPS = {group: {k for k, g in ATTR.items() if g == group} for group in LEXICON}


def category(word):
    if word.isdigit():
        return "number"
    return ("short" if len(word) <= 4 else "long") if word not in TYPES else TYPES[word]


TYPES = {word: group for group, words in LEXICON.items() for word in words.split()}


def tokenize(text):
    return WORD.findall(text.lower())


def encode(documents, utility):
    """Write before seeing a query. All scratch strings are local to this call."""
    out = np.zeros(len(documents), dtype=DTYPE)
    for row, words in zip(out, documents):
        row["length"] = len(words)
        selected = words[:WIDTH]
        if utility and len(words) > WIDTH:
            tail = sorted(dict.fromkeys(words[CORE:]), key=lambda w: -utility.get(category(w), 0))
            priority = [w for w in tail if utility.get(category(w), 0) > 0 and w not in words[:CORE]]
            # Keep untouched slots in original order if there is no credited token.
            if priority:
                selected = (words[:CORE] + priority[:4] +
                            [w for w in words[CORE:WIDTH] if w not in priority])[:WIDTH]
        row["words"][:len(selected)] = [fingerprint(w) for w in selected]
    return out


def fixed_bm25(index, query, width):
    """Okapi with a fixed original length denominator across all writes."""
    rows = [Counter(int(w) for w in doc[:width] if w) for doc in index["words"]]
    dfs = Counter(w for doc in rows for w in doc)
    n = len(rows)
    length = index["length"]
    norm = 1.5 * (.25 + .75 * length / max(1., length.mean()))
    result = np.zeros(n)
    for word in query:
        freq = np.array([doc[word] for doc in rows], dtype=float)
        idf = np.log((n + 1) / (dfs[word] + .5))
        result += idf * 2.5 * freq / (freq + norm)
    return result


def requirements(query):
    """Only a single explicit requested attribute value activates each group."""
    required = []
    for group in GROUPS.values():
        asked = set(query) & group
        if len(asked) == 1:
            required.append((asked.pop(), group))
    return required


def signals(words, tokens, required):
    keys = set(words)
    matches = len(set(words[CORE:]) & tokens)
    conflicts = sum(want not in keys and not group.isdisjoint(keys) for want, group in required)
    return matches, conflicts


def features(index, query, base=None):
    if base is None:
        base = fixed_bm25(index, query, CORE)
    tokens = set(query)
    required = requirements(tokens)
    aux = [signals(list(map(int, words)), tokens, required) for words in index["words"]]
    return np.column_stack((base, aux))


def rank(scores):
    return np.argsort(scores)[::-1]


def standard(x):
    return x @ np.array([1., 1., -3.])


def train(rows, bm25, fit):
    """Training-only access to relevance. Return category rates and three coefficients."""
    credit = {"positive": Counter(), "negative": Counter()}
    cost = {k: Counter() for k in credit}
    stats = Counter()
    for ex in rows:
        docs = [tokenize(doc) for doc in ex.docs]
        query = tokenize(ex.query)
        full = bm25(docs).get_scores(query)
        keys = [fingerprint(w) for w in query]
        required = requirements(keys)
        stats["explicit_attribute_queries"] += bool(required)
        index = encode(docs, {})
        x = features(index, keys)
        scores = standard(x)
        order = rank(scores)
        gold = ex.relevant()
        for pos in sorted(gold - set(order[:5])):
            for neg in order[:5]:
                if neg in gold or full[pos] <= full[neg] or scores[pos] >= scores[neg]:
                    continue
                stats["inversions"] += 1
                for role, i in [("positive", pos), ("negative", neg)]:
                    original = list(map(int, index["words"][i]))
                    for word in dict.fromkeys(docs[i][WIDTH:]):
                        restored = fingerprint(word)
                        if restored in original:
                            continue
                        stats[role + "_replays"] += 1
                        kind = category(word)
                        cost[role][kind] += 8
                        match, conflict = signals(original[:-1] + [restored], set(keys), required)
                        diff = match - x[i, 1] - 3 * (conflict - x[i, 2])
                        if role == "negative":
                            flip = conflict > x[i, 2] and scores[neg] + diff < scores[pos]
                        else:
                            flip = match > x[i, 1] and scores[pos] + diff > scores[neg]
                        credit[role][kind] += int(flip)
    learned = {r: {k: n / cost[r][k] for k, n in credit[r].items() if n} for r in credit}

    diffs = []
    for ex in rows:
        index = encode([tokenize(d) for d in ex.docs], learned["negative"])
        x = features(index, [fingerprint(w) for w in tokenize(ex.query)])
        gold = ex.relevant()
        hard = [i for i in rank(standard(x)) if i not in gold][:10]
        diffs.extend(x[p] - x[n] for p in sorted(gold) for n in hard)
    if diffs:
        delta = np.stack(diffs)
        model = fit(fit_intercept=False, max_iter=500, random_state=17).fit(
            np.vstack((delta, -delta)), [1] * len(delta) + [0] * len(delta))
        learned["hard"] = model.coef_[0].tolist()
    else:
        learned["hard"] = [1., 1., -3.]
    stats["pairwise_differences"] = len(diffs)
    stats["positive_flips"] = sum(credit["positive"].values())
    stats["negative_flips"] = sum(credit["negative"].values())
    return learned, dict(stats)


def write(docs, model):
    words = [tokenize(doc) for doc in docs]
    policies = {"prefix": {}, "M1": model["negative"], "positive": model["positive"],
                "hand": {group: 1 for group in GROUPS}}
    return {name: encode(words, utility) for name, utility in policies.items()}


def retrieve(indexes, text, model):
    query = [fingerprint(w) for w in tokenize(text)]
    prefix = indexes["prefix"]
    base = fixed_bm25(prefix, query, CORE)
    ranks = {"bm25_32": rank(fixed_bm25(prefix, query, WIDTH))}
    for name, index in indexes.items():
        x = features(index, query, base)
        ranks[name] = rank(standard(x))
        if name == "M1":
            ranks["hard"] = rank(x @ model["hard"])
            ranks["no_penalty"] = rank(x[:, 0] + x[:, 1])
    return ranks
