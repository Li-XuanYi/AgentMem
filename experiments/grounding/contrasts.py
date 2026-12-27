"""Audit opposite first attempts. Call and user ordinals start at 1, trials keep their IDs.

Compare user messages and tool content literally, with no inference about intent.
Only the per-trace prefix before dispatch counts as available at that decision.
The response to the first differing call itself counts as after dispatch.
"""

from collections import defaultdict
from itertools import combinations, zip_longest
import json
from pathlib import Path
import sys

from ..nexttask.tau import visible
from .sandbox import MODELS, Sandbox, Score, calls


def first(left, right):
    return next((i for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=object()), 1)
                 if a != b), None)


def timeline(trace):
    """Check serial dispatch and receipt alignment before comparing by call number."""
    plan = list(calls(trace))
    replies = [(i, z) for i, z in enumerate(trace) if z["role"] == "tool"]
    previous = -1
    for (pos, name, _), (end, reply) in zip(plan, replies, strict=True):
        item, = trace[pos]["tool_calls"]
        if not (previous < pos < end and name == reply["name"]
                and item["id"] == reply["tool_call_id"]):
            raise ValueError("expected sequential matched calls")
        previous = end
    users = [(i, z["content"]) for i, z in enumerate(trace) if z["role"] == "user"]
    return plan, [z["content"] for _, z in replies], users


def compare(a, b):
    left, x, u = timeline(a["traj"])
    right, y, v = timeline(b["traj"])
    arg = first([z[2] for z in left], [z[2] for z in right])
    out = first(x, y)
    user = first([s for _, s in u], [s for _, s in v])
    result = dict(first_arg_call=arg, first_output_call=out, first_user_message=user,
                  output_tool=left[out-1][1] if out else None)
    if arg is not None:
        i, tool, p = left[arg-1]
        j, _, q = right[arg-1]
        before_a = [s for pos, s in u if pos < i]
        before_b = [s for pos, s in v if pos < j]
        sizes = [len(before_a), len(before_b)]
        missing = object()
        keys = sorted(k for k in p.keys() | q.keys() if p.get(k, missing) != q.get(k, missing))
        result.update(arg_tool=tool, arg_fields=keys, user_counts_before=sizes,
                      user_diff_before=before_a != before_b,
                      same_last_user_before=before_a[-1] == before_b[-1] if min(sizes) else None,
                      same_last_two_users_before=(before_a[-2:] == before_b[-2:]
                                                  if min(sizes) >= 2 else None),
                      output_diff_before=x[:arg-1] != y[:arg-1],
                      output_diff_after=x[arg-1:] != y[arg-1:])
    return result


def run(logs, fixture):
    world = Sandbox(fixture/"data", fixture/"tools")
    pairs = []
    groups = records = 0
    for model in MODELS:
        for domain in ("retail", "airline"):
            rows = json.loads((logs/f"{model}-{domain}.json").read_bytes())
            buckets = defaultdict(list)
            for row in sorted(rows, key=lambda r: (r["task_id"], r["trial"])):
                if row["trial"] % 2 == 0:
                    buckets[row["task_id"], visible(row["traj"])[0]].append(row)
            for (task, _), group in buckets.items():
                if len({r["reward"] for r in group}) < 2:
                    continue
                groups += 1
                records += len(group)
                for a, b in combinations(group, 2):
                    if a["reward"] == b["reward"]:
                        continue
                    strict = None
                    if domain == "retail":
                        strict = [bool(Score(world, r).strict) for r in (a, b)]
                    pairs.append(dict(group=groups, model=model, domain=domain, task_id=task,
                                      trials=[a["trial"], b["trial"]],
                                      published=[bool(a["reward"]), bool(b["reward"])],
                                      strict=strict, **compare(a, b)))
    changed = [p for p in pairs if p["first_arg_call"] is not None]
    scored = [p["strict"] for p in pairs if p["strict"] is not None]
    counts = dict(groups=groups, records=records, contrasts=len(pairs), different_args=len(changed),
                  different_users=sum(p["first_user_message"] is not None for p in pairs),
                  user_diff_before=sum(p["user_diff_before"] for p in changed),
                  same_last_two_users_before=sum(p["same_last_two_users_before"] is True
                                                 for p in changed),
                  output_diff_before=sum(p["output_diff_before"] for p in changed),
                  output_diff_after=sum(p["output_diff_after"] for p in changed),
                  first_output_at_arg_call=sum(p["first_output_call"] == p["first_arg_call"]
                                               for p in changed),
                  rescored=len(scored), no_longer_opposite=sum(a == b for a, b in scored))
    return dict(counts=counts, pairs=pairs)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
