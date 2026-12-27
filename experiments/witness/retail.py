"""Extract conditional order-ID probes from a local retail trajectory export.

The reader gets the replacement item IDs and the preceding read-only tool
results. The recorded order ID is the target. Reward, reference actions and
the result of the current call are used only to label the strict subset.
Raw records returned by extract() are for in-memory use only.
"""

import argparse
import json
from pathlib import Path


READS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "list_all_product_types",
    "calculate",
}
REPLACEMENTS = {"exchange_delivered_order_items", "modify_pending_order_items"}


def _matches_reference(actions, name, gold, query):
    return any(
        action["name"] == name
        and action["kwargs"].get("order_id") == gold
        and sorted(action["kwargs"].get("new_item_ids", ())) == sorted(query)
        for action in actions
    )


def extract(path: str | Path, *, broad: bool = False) -> list[dict]:
    """Return one example per qualifying call, in file and message order.

    group is a zero-based user index assigned in order of first appearance.
    position is the assistant call's zero-based index in the full trajectory.
    gap counts positions since the latest matching order lookup response.
    history contains (response position, tool name, parsed JSON) tuples.
    broad keeps calls even if a unique two-hop answer is unavailable.
    """
    groups = {}
    examples = []
    for row in json.loads(Path(path).read_text(encoding="utf-8-sig")):
        task = row["info"]["task"]
        group = groups.setdefault(task["user_id"], len(groups))
        history = []
        orders = {}
        products = {}
        trajectory = row["traj"]
        for index, message in enumerate(trajectory):
            if message["role"] != "tool":
                continue
            name = message["name"]
            if name not in READS and name not in REPLACEMENTS:
                continue
            try:
                result = json.loads(message["content"])
            except json.JSONDecodeError:
                # Some lookups and errors have plain text responses.
                result = None
            if name in READS:
                if result is None:
                    continue
                history.append((index, name, result))
                if name == "get_order_details":
                    items = result["items"]
                    orders[result["order_id"]] = (
                        index,
                        {item["product_id"] for item in items},
                        {item["item_id"] for item in items},
                    )
                elif name == "get_product_details":
                    for variant in result["variants"].values():
                        products[variant["item_id"]] = result["product_id"]
                continue

            # This export has one tool call per assistant message.
            position = index - 1
            call, = trajectory[position]["tool_calls"]
            if call["id"] != message["tool_call_id"] or call["function"]["name"] != name:
                raise ValueError("Tool result does not match its preceding call")
            args = json.loads(call["function"]["arguments"])
            gold = args["order_id"]
            query = tuple(args["new_item_ids"])
            if len(orders) < 2 or gold not in orders or not query:
                continue
            gap = position - orders[gold][0]
            if gap < 8:
                continue
            if not broad:
                if not all(item in products for item in query):
                    continue
                # Exclude one-hop answers and require a unique two-hop match.
                if any(not items.isdisjoint(query) for _, _, items in orders.values()):
                    continue
                needed = {products[item] for item in query}
                matches = {oid for oid, (_, ids, _) in orders.items() if needed <= ids}
                if matches != {gold}:
                    continue
            strict = (
                row["reward"] == 1
                and isinstance(result, dict)
                and _matches_reference(task["actions"], name, gold, query)
            )
            examples.append({
                "group": group,
                "task": row["task_id"],
                "trial": row["trial"],
                "position": position,
                "gap": gap,
                "strict": strict,
                "gold": gold,
                "query": query,
                "history": history.copy(),
            })
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Local retail.json file")
    rows = extract(parser.parse_args().path)
    for label, subset in (("all", rows), ("strict", [e for e in rows if e["strict"]])):
        print(
            label,
            f"events={len(subset)}",
            f"trajectories={len({(e['task'], e['trial']) for e in subset})}",
            f"tasks={len({e['task'] for e in subset})}",
            f"users={len({e['group'] for e in subset})}",
        )
