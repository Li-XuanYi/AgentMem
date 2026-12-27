"""Data and evaluation boundaries for LongMemEval-S user-session retrieval."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import comb
from pathlib import Path
import json
import numpy as np


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Example:
    qid: str
    docs: list[str]
    query: str
    ids: list[str]
    evidence: set[str]
    hashes: list[str]
    dates: list[str]

    def relevant(self):
        return {i for i, label in enumerate(self.ids) if label in self.evidence}


def example(row):
    """Only this adapter sees has_answer, question_id and session IDs."""
    docs, ids, hashes = [], [], []
    for sid, session in zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True):
        turns = [t for t in session if t["role"] == "user"]
        doc = " ".join(t["content"] for t in turns)
        docs.append(doc)
        hashes.append(sha256(" ".join(doc.casefold().split()).encode()).hexdigest())
        if "answer" in sid and not any(t["has_answer"] for t in turns):
            sid = sid.replace("answer", "noans")
        ids.append(sid)
    evidence = {sid for sid in ids if "answer" in sid}
    return Example(row["question_id"], docs, row["question"], ids, evidence, hashes,
                   row["haystack_dates"])


def signatures(rows):
    evidence, background = set(), set()
    for row in rows:
        for sid, sig in zip(row.ids, row.hashes):
            (evidence if sid in row.evidence else background).add(sig)
    return evidence, background


def split(raw):
    """Split before filtering, then drop any tainted development rows only."""
    dev, test, counts = [], [], Counter()
    if len({r["question_id"] for r in raw}) != len(raw):
        raise ValueError("Duplicate question ID")
    for index, item in enumerate(sorted(raw, key=lambda r: r["question_id"])):
        group = "test" if index % 5 else "dev"
        counts[group + "_raw"] += 1
        if "_abs" in item["question_id"]:
            counts[group + "_abs"] += 1
            continue
        row = example(item)
        if not row.evidence:
            counts[group + "_no_user_evidence"] += 1
            continue
        (dev if group == "dev" else test).append(row)
    te, tb = signatures(test)
    def overlap(rows):
        de, db = signatures(rows)
        return {"evidence_evidence": len(de & te), "background_background": len(db & tb),
                "dev_evidence_test_background": len(de & tb), "dev_background_test_evidence": len(db & te)}
    before = overlap(dev)
    eligible = []
    for row in dev:
        de, db = signatures([row])
        if de & te or de & tb or db & te:
            counts["dev_excluded_session_collision"] += 1
        else:
            eligible.append(row)
    audit = {"exclusions_and_raw": dict(counts), "hash_intersections_before": before,
             "hash_intersections_after": overlap(eligible)}
    for name, rows in [("dev", eligible), ("test", test)]:
        audit[name] = {"n": len(rows), "sessions": sum(len(r.docs) for r in rows),
                       "evidence_histogram": dict(Counter(len(r.evidence) for r in rows)),
                       "over_five": sum(len(r.evidence) > 5 for r in rows)}
    return eligible, test, audit


def clusters(rows):
    """Question groups sharing an evidence session, including transitive overlap."""
    labels = np.arange(len(rows))
    seen = {}
    for index, row in enumerate(rows):
        for i in sorted(row.relevant()):
            other = seen.setdefault(row.hashes[i], index)
            labels[labels == labels[index]] = labels[other]
    return np.unique(labels, return_inverse=True)[1]


def metrics(order, row):
    """Matches official dcg: discounts start at 1/log2(2) for rank 2."""
    labels = [row.ids[i] for i in order[:5]]
    hits = np.array([sid in row.evidence for sid in labels], float)
    weights = 1 / np.log2([2, 2, 3, 4, 5])
    ideal = min(5, len(row.relevant()))
    return (float(bool(row.evidence.intersection(labels))), float(row.evidence.issubset(labels)),
            float(hits @ weights[:len(hits)] / weights[:ideal].sum()))


def paired(a, b, groups):
    """Bootstrap clusters and exactly enumerate the signed-sum null by convolution."""
    delta = (np.asarray(a) - np.asarray(b)).astype(int)
    _, labels = np.unique(groups, return_inverse=True)
    totals = np.bincount(labels, weights=delta).astype(int)
    sizes = np.bincount(labels)
    rng = np.random.default_rng(17)
    draws = rng.integers(0, len(sizes), size=(10_000, len(sizes)))
    changes = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    weights = Counter(abs(int(t)) for t in totals if t)
    null = Counter({0: 1})
    for val, count in weights.items():
        expanded = Counter()
        for k in range(count + 1):
            factor = comb(count, k)
            for score, freq in null.items():
                expanded[score + (2*k-count)*val] += freq * factor
        null = expanded
    tail = sum(freq for score, freq in null.items() if abs(score) >= abs(delta.sum()))
    return {"n": len(a), "clusters": len(totals), "gain": int((delta > 0).sum()),
            "loss": int((delta < 0).sum()), "delta": float(delta.mean()),
            "ci95": np.quantile(changes, [.025, .975]).tolist(),
            "p": tail / sum(null.values())}


if __name__ == "__main__":
    path = Path(".aris/longmemeval/longmemeval_s_cleaned.json")
    dev, test, audit = split(json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps(audit, indent=2))
