"""Reconstruct the five-way family and prefix sensitivity from recorded results."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .story.study import data, sig


ROOT = Path(__file__).resolve().parent


def holm(p):
    out = {}
    prev = 0.
    for i, (name, value) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        if not 0 <= value <= 1:
            raise ValueError("Invalid p")
        prev = out[name] = min(1., max(prev, (len(p)-i)*value))
    return out


def leaders(stories):
    seen = set(stories)
    return [next(s[:i] for i in range(1, len(s)+1) if s[:i] in seen) for s in stories]


def permutation(deltas):
    """Exact two-sided sign-flip tail, signed integral cluster sums."""
    dist = Counter({0: 1})
    for delta in deltas:
        if not delta:
            continue
        nxt = Counter()
        for prior, count in dist.items():
            nxt[prior-delta] += count
            nxt[prior+delta] += count
        dist = nxt
    return sum(n for x, n in dist.items() if abs(x) >= abs(sum(deltas))) / sum(dist.values())


def prefix_check(bits, length):
    import numpy as np

    groups = defaultdict(list)
    for block, task in enumerate(["qa2", "qa3"]):
        ids = leaders([sig(r) for r in data(task, length)])
        for i, name in enumerate(ids):
            groups[task, name].append(100 * block + i)
    sizes = np.array(list(map(len, groups.values())))
    result = {"clusters": len(groups), "sizes": dict(Counter(map(int, sizes)))}
    for method in ("B1", "B3"):
        delta = [int(x) - int(y) for x, y in zip(bits[method], bits["published"], strict=True)]
        sums = [sum(delta[i] for i in ids) for ids in groups.values()]
        idx = np.random.default_rng(17).integers(len(sizes), size=(20000, len(sizes)))
        draws = np.array(sums)[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        result[method] = dict(nonzero=sum(bool(x) for x in sums), p=permutation(sums),
                              ci_pp=np.percentile(100*draws, [2.5, 97.5]).round(3).tolist())
    return result


def read(path):
    return json.loads(path.read_bytes())


def run(retrieval):
    stories = read(ROOT / "story/results.json")
    tools = read(ROOT / "tools/result.json")["test"]["paired"]
    memory = read(retrieval)
    raw = {k: stories["length"]["16k"]["paired"][k + "-published"]["p"] for k in ("B1", "B3")}
    raw.update({k: memory["primary"][k]["p"] for k in ("M1", "M2")})
    raw["T2"] = tools["replace-skip"]["p_flip"]
    sensitivity = {k: prefix_check(bits, k) for k, bits in stories["bits_qa2_then_qa3"].items()}
    alt = dict(raw, **{k: sensitivity["16k"][k]["p"] for k in ("B1", "B3")})
    return dict(primary=raw, holm=holm(raw), prefix=sensitivity, prefix_holm=holm(alt),
                alternative_T2_guard=holm(dict(alt, T2=tools["reversal-original"]["p_flip"])),
                bonferroni21={k: min(1, 21*v) for k, v in alt.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--retrieval", type=Path, default=Path(".aris/pilot35m/summary.json"))
    args = cli.parse_args()
    report = json.dumps(run(args.retrieval), indent=2)
    (ROOT / "comparisons.json").write_text(report + "\n", encoding="utf-8")
    print(report)
