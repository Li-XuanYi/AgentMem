"""A label-free check for distinct later requests after identical visible prefixes."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from .bench import DOMAINS


def visible(m):
    arms = tuple(tuple((e["action"], e["text"]) for e in m["arms"][side]) for side in "AB")
    return (m["task"], m["rules"]), arms, tuple(sorted(m["action_set"]))


def at_cut(rows, t):
    menus, forks, eligible = defaultdict(set), defaultdict(set), {}
    for name, (initial, (a, b), menu) in rows.items():
        if min(len(a), len(b)) <= t:
            continue
        x, y = (initial, a[:t]), (initial, b[:t])
        for key in (x, y):
            menus[key].add(menu)
        # Only pairs for which the entire post-cut history is literally identical.
        if x != y and a[t:] == b[t:]:
            eligible[name] = (x, y)
            forks[frozenset((x, y))].add(menu)
    out = Counter()
    for x, y in eligible.values():
        left, right = len(menus[x]) > 1, len(menus[y]) > 1
        out.update(eligible=1, any_side=int(left or right), a=int(left), b=int(right),
                   both=int(left and right), common=int(len(menus[x] & menus[y]) >= 2),
                   matched=int(len(forks[frozenset((x, y))]) >= 2))
    return out


def audit(root):
    by_cut, by_domain, summary = defaultdict(Counter), {}, Counter()
    for domain in DOMAINS:
        with (Path(root) / (domain + "_mem.jsonl")).open(encoding="utf-8") as fp:
            rows = {m["pair_id"]: visible(m) for m in map(json.loads, fp)}
        assert len(rows) == 100
        horizon = max(len(h) for _, arms, _ in rows.values() for h in arms)
        report = Counter()
        for t in range(1, horizon):
            values = at_cut(rows, t)
            report.update(values)
            by_cut[t].update(values)
        by_domain[domain] = report
        summary.update(report)
    return {"summary_pair_cuts": summary, "by_domain_pair_cuts": by_domain,
            "by_cut": {t: c for t, c in by_cut.items() if c}}


if __name__ == "__main__":
    data = audit(sys.argv[1])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(data["summary_pair_cuts"])
    for t in [8, 16, 24, 32]:
        print(t, data["by_cut"][t])
