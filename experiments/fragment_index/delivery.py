"""Oracle text-length decomposition only. Never used by a writer or reader."""
from collections import Counter
from dataclasses import replace
from math import inf

from experiments.decision_memory.retrieval import benchmark
from .data import ROOT, TARGET, HASH, read, save
from .read_caps import CAPS, PREDICTIONS_SHA, prefixes


def excerpts(session):
    users = [turn for turn in session if turn["role"] == "user"]
    marked = [i for i, turn in enumerate(users) if turn["has_answer"]]
    if not marked:
        raise ValueError("user evidence expected")
    texts = [turn["content"] for turn in users]
    return {"full": " ".join(texts), "span": " ".join(texts[marked[0]:marked[-1]+1]),
            "marked": " ".join(texts[i] for i in marked)}


def diagnostic(row, sessions, ranks):
    selected = {i: excerpts(sessions[i]) for i in row.relevant()}
    if len(selected) != len(row.evidence):
        raise ValueError("ambiguous evidence")
    result = {}
    for mode in ("full", "span", "marked"):
        docs = list(row.docs)
        for i, variants in selected.items():
            if variants["full"] != docs[i]:
                raise ValueError("inconsistent text")
            docs[i] = variants[mode]
        nbytes = len("\n".join(docs[i] for i in sorted(selected)).encode("utf8"))
        item = replace(row, docs=docs)
        result[mode] = {"evidence_bytes": nbytes, "within_five": len(selected) <= 5,
                        "prefix": {m: prefixes(item, ranks[m]) for m in ("half", "no_local")}}
    return result


def summarize(rows, cap):
    out = {}
    for mode in ("full", "span", "marked"):
        counts = Counter()
        for row in rows:
            x = row[mode]
            long = row["full"]["evidence_bytes"] > cap
            ok = x["evidence_bytes"] <= cap
            counts["full_exceeds_bytes"] += long
            counts["fits_bytes"] += ok
            counts["fits_both"] += ok and x["within_five"]
            counts["long_now_fits_both"] += long and ok and x["within_five"]
            for method, prefix in x["prefix"].items():
                hit = prefix.complete(cap)
                if hit and not (ok and x["within_five"]):
                    raise AssertionError("prefix violates lower bound")
                counts[method] += hit
                counts["long_now_"+method] += long and hit
        out[mode] = dict(counts)
    return out


def main():
    raw = read(TARGET, HASH[TARGET])
    _, test, _ = benchmark.split(raw)
    records = {q["question_id"]: q for q in raw}
    ranks = read(ROOT/"predictions.json", PREDICTIONS_SHA)
    base = read(ROOT/"read_caps.json")["caps"]
    results = [diagnostic(r, records[r.qid]["haystack_sessions"], ranks[r.qid]) for r in test]
    caps = {}
    for cap in CAPS:
        key = "unlimited" if cap == inf else str(cap)
        table = summarize(results, cap)
        for method in ("half", "no_local"):
            if table["full"][method] != base[key]["methods"][method]["correct"]:
                raise AssertionError("failed to reproduce frozen result")
        caps[key] = table
    save(ROOT/"delivery.json", dict(analysis="post hoc oracle", n=len(test), caps=caps))
    print(caps["4096"])


if __name__ == "__main__":
    main()
