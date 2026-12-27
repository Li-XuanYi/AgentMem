"""Lock the four-arm cohort using visible evidence and structural boundaries only."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.grounding.sandbox import DIGESTS, MODELS, calls, read
from experiments.grounding.stream import scan


HERE = Path(__file__).resolve().parent
LOGS = Path(".aris/tau-59a200c")
FIXTURE = Path(".aris/grounding-59a200c")
STATE = {"modify_pending_order_items": "pending",
         "exchange_delivered_order_items": "delivered"}


def packed(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def split(task):
    return "dev" if task % 5 == 0 else "test"


def terminal(trace):
    """The suffix supplies only the boundary, never the planner input."""
    seq = list(calls(trace))
    if not any(name in DIGESTS for _, name, _ in seq):
        return "no_write"
    turn, name, _ = seq[-1]
    if name not in DIGESTS:
        return "later_tool"
    if len(trace[turn]["tool_calls"]) != 1:
        return "parallel_calls"
    tail = trace[turn+1:]
    if ([m["role"] for m in tail] != ["tool", "assistant", "user"]
            or "###STOP###" not in (tail[-1].get("content") or "")):
        return "no_immediate_stop"
    if name not in STATE:
        return "other_terminal_write"
    return trace[:turn+1]


def receipts(prefix):
    for msg in prefix:
        if msg["role"] == "tool":
            try:
                data = json.loads(msg["content"])
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict):
                yield data


def proposals(prefix):
    """Conservative visible preconditions. No speculative tool calls or label access."""
    seq = list(calls(prefix))
    _, name, args = seq[-1]
    docs = list(receipts(prefix))
    order = next((d for d in reversed(docs) if d.get("order_id") == args["order_id"]), None)
    if not order or order.get("status") != STATE[name]:
        return "missing_or_wrong_order_state"
    payment = args["payment_method_id"]
    if (payment.startswith("gift_card") or
            payment not in {x["payment_method_id"] for x in order["payment_history"]}):
        return "payment_not_observed_non_gift"
    old, new = args["item_ids"], args["new_item_ids"]
    items = {i["item_id"]: i["product_id"] for i in order["items"]}
    if len(old) != len(new) or Counter(old) - Counter(i["item_id"] for i in order["items"]):
        return "inconsistent_items"
    products = {d["product_id"]: d["variants"] for d in docs if "variants" in d}
    if not all(products.get(items[i], {}).get(j, {}).get("available") for i, j in zip(old, new)):
        return "unverified_original_variant"

    slots, peak, _ = scan(prefix)
    reason = "no_three_variants"
    for slot in slots:
        if slot.call != len(seq)-1 or slot.path[0] != "new_item_ids":
            continue
        index = slot.path[1]
        table = json.loads(prefix[slot.table_turn]["content"])
        if table.get("product_id") != items[old[index]]:
            continue
        pool = [j for j, key in enumerate(slot.keys)
                if key not in old + new and table["variants"][key]["available"]]
        if len(pool) < 2:
            continue

        def hits(j):
            return tuple(sum((e.mask >> j) & 1 for e in slot.full if e.channel.startswith(role))
                         for role in ("user/", "assistant/"))

        scores = {j: hits(j) for j in pool + [slot.original]}
        alt = max(pool, key=scores.get)
        unrelated = min(pool, key=scores.get)
        if scores[alt][0] == 0 or scores[unrelated][0] != 0:
            reason = "no_user_contrast"
            continue
        a, b = scores[alt], scores[slot.original]
        binding = tuple((x > y) - (x < y) for x, y in zip(a, b))
        return dict(tool=name, index=index, binding=binding, peak_compact_bytes=peak,
                    history_messages=len(prefix)-1, events=len(slot.full),
                    assistant_hits_control=scores[unrelated][1],
                    variants=(slot.keys[alt], slot.keys[unrelated]))
    return reason


def prepare(logs=LOGS, fixture=FIXTURE):
    paths = [logs / (m + "-retail.json") for m in MODELS]
    paths += [fixture / "data" / (name + ".json") for name in ("orders", "products", "users")]
    manifest = {"sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}}
    cohort = []
    for part in ("dev", "test"):
        counts, tasks, audit, ids, seen = Counter(), set(), [], [], set()
        for model, row in read(logs):
            task = row["task_id"]
            if split(task) != part:
                continue
            tag = (model, task, row["trial"])
            if tag in seen:
                raise ValueError(f"duplicate trial {tag}")
            seen.add(tag)
            tasks.add(task)
            prefix = terminal(row["traj"])
            result = prefix if isinstance(prefix, str) else proposals(prefix)
            audit.append([tag, result])
            if isinstance(result, str):
                counts[result] += 1
            else:
                ids.append(tag)
                cohort.append((tag, prefix, result, row["info"]["task"]))
        manifest[part] = dict(traces=len(seen), tasks=len(tasks), excluded=counts,
                              eligible=len(ids), eligible_tasks=len({t[1] for t in ids}),
                              ids=ids, audit_sha256=sha256(packed(audit)).hexdigest())
    return manifest, cohort


if __name__ == "__main__":
    manifest, _ = prepare()
    path = HERE / "queue.json"
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf8") != payload:
        raise ValueError("inputs or queue changed, refusing to overwrite the existing lock")
    path.write_text(payload, encoding="utf8")
    for name in ("dev", "test"):
        print(name, {k: v for k, v in manifest[name].items() if k != "ids"})
