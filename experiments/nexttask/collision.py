"""Post-hoc collision audit on first attempts only. No training or raw values exported."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from .tau import visible


def fields(z):
    """Separate repeated objects from values by first-seen renaming."""
    args, links, names = {}, {}, {}
    seen = set()

    def leaves(value, path):
        if isinstance(value, dict):
            for k, v in sorted(value.items()):
                yield from leaves(v, path+"."+k)
        elif isinstance(value, list):
            for j, v in enumerate(value):
                yield from leaves(v, path+"["+str(j)+"]")
        else:
            yield path, json.dumps(value, sort_keys=True)

    count = Counter()
    for turn in z:
        for act in turn.get("tool_calls") or ():
            f = act["function"]
            raw = f["arguments"]
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    raw = {"unparsed": raw}
            tool = f["name"]
            count[tool] += 1
            for path, value in leaves(raw, tool):
                key = path, count[tool]
                args[key] = value
                links[key] = names.setdefault(value, len(names)), value in seen
        if turn["role"] == "tool":
            try:
                data = json.loads(turn.get("content") or "")
            except (ValueError, TypeError):
                data = turn.get("content")
            seen.update(v for _, v in leaves(data, ""))
    return args, links


def audit(records):
    buckets = defaultdict(list)
    for (task, trial), x in sorted(records.items()):
        if trial % 2 == 0:
            buckets[task, visible(x["traj"])[0]].append(
                (fields(x["traj"]), (x["reward"], records[task, trial+1]["reward"])))
    counts = Counter()
    diffs = Counter()
    for group in buckets.values():
        if len({y[0] for _, y in group}) < 2:
            continue
        y = {r for _, r in group}
        counts.update(groups=1, records=len(group),
                      opposite=int((0, 1) in y and (1, 0) in y))
        flags = []
        for ((a, eq_a), u), ((b, eq_b), v) in combinations(group, 2):
            if u[0] == v[0]:
                continue
            flags.append((a != b, eq_a != eq_b))
            counts.update(contrasts=1, different_args=int(a != b),
                          different_links=int(eq_a != eq_b),
                          different_either=int(a != b or eq_a != eq_b))
            diffs.update({path for path, pos in set(a) | set(b)
                          if a.get((path, pos)) != b.get((path, pos))})
        counts.update(all_separated_args=int(all(x for x, _ in flags)),
                      all_separated_links=int(all(y for _, y in flags)),
                      all_separated_either=int(all(a or b for a, b in flags)))
    # Public tool field *names* only. Exclude dynamically keyed paths.
    share = {k: v for k, v in diffs.items() if k.count(".") == 1 and
             all(c.islower() or c in "_." for c in k) and v > 1}
    return dict(counts=counts, repeated_paths=share)


def run(root):
    report = {}
    for family in ("gpt-4o", "sonnet-35-new"):
        for domain in ("retail", "airline"):
            name = family+"-"+domain
            data = json.loads((root/(name+".json")).read_bytes())
            report[name] = audit({(x["task_id"], x["trial"]): x for x in data})
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
