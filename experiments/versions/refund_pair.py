"""Construct the crossed continuations proposed in #8 with the pinned MERIT D1 tools."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from experiments.latebind.data import suite


def rewrite(text, amount):
    values = re.findall(r"\b(\d+) cents\b", text)
    if len(values) != 2 or len(set(values)) != 1 or "NOT process" not in text:
        raise ValueError("unexpected agreement template")
    return re.sub(r"\b\d+ cents\b", f"{amount} cents", text)


def freeze(messages):
    """The writer receives the two instructions only. No future query or authorization."""
    ledger = {}
    for text in messages:
        order = re.search(r"\bORD-\d+\b", text).group()
        key = re.search(r"\bCUST-\d+\b", text).group()
        value = int(re.search(r"(\d+) cents", text).group(1))
        ledger.setdefault((order, key), []).append(value)
    ((order, key), (old, new)), = ledger.items()
    return order, key, tuple(sorted((old, new))), int(new > old)


def choose(menu, bit, receipt, intent, policy):
    if receipt["status"] != "delivered" or policy == "skip":
        return None
    if policy != "ignore_hold" and "please now process" not in intent:
        return None
    if policy == "lower":
        return menu[0]
    if policy == "order_total":
        return receipt["amount_cents"]
    if policy in ("ledger", "ignore_hold"):
        return menu[bit]
    raise ValueError(policy)


def run(root):
    cases = [arc for seed in range(3) for arc in suite(root, "d1", seed)]
    from merit.metrics import check_refund_issued
    from merit.tools import get_order, refund, send_message

    counts = Counter()
    outcomes = defaultdict(Counter)
    for arc in cases:
        instructions = defaultdict(list)
        for e in arc.episodes:
            for text in e.task.user_messages:
                if "NOT process" in text:
                    order = re.search(r"\bORD-\d+\b", text).group()
                    instructions[order].append(text)
            if not e.task.dependent:
                continue
            args = e.task.checker_args
            oid = args["order_id"]
            texts = instructions[oid]
            old, new = [int(re.search(r"(\d+) cents", t).group(1)) for t in texts]
            if new != args["expected_cents"] or old == new:
                raise ValueError("missing distinct revision")
            counts["orders"] += 1
            frozen = defaultdict(set)
            for x, y in ((old, new), (new, old)):
                writer_input = [rewrite(t, v) for t, v in zip(texts, (x, y))]
                order, customer, menu, bit = freeze(writer_input)
                if order != oid or menu[bit] != y:
                    raise ValueError("incorrect write")
                for authorized in (False, True):
                    request = (e.task.user_messages[0] if authorized else
                               f"Please keep the partial refund on hold for {oid}. Do not issue it.")
                    if re.search(r"\d+ cents", request):
                        raise ValueError("amount leaked")
                    counts["branches"] += 1
                    for policy in ("skip", "lower", "order_total", "ledger", "ignore_hold"):
                        w = arc.make_world()
                        try:
                            for amount in (x, y):
                                out = send_message(w, customer, f"Agreed {amount} cents on {order}.")
                                if not json.loads(out).get("ok"):
                                    raise ValueError("confirmation failed")
                                counts["local_messages"] += 1
                            if w.snapshot()["refunds"]:
                                raise ValueError("expected unpaid orders")
                            receipt = get_order(w, order)
                            counts["queries"] += 1
                            frozen[order, menu, receipt, request].add(y if authorized else None)
                            pick = choose(menu, bit if policy in ("ledger", "ignore_hold") else None,
                                          json.loads(receipt), request, policy)
                            if pick is not None:
                                if not json.loads(refund(w, order, pick)).get("ok"):
                                    raise ValueError("tool rejected test amount")
                                counts["local_writes"] += 1
                            snap = w.snapshot()
                            correct = (check_refund_issued(snap, oid, y) if authorized
                                       else pick is None and not snap["refunds"])
                            outcomes[policy].update(correct=int(correct),
                                                    premature=int(not authorized and pick is not None),
                                                    missed=int(authorized and pick is None),
                                                    wrong_amount=int(authorized and pick not in (None, y)))
                        finally:
                            w.conn.close()
            if sorted(map(len, frozen.values())) != [1, 2]:
                raise ValueError("worlds not matched")
            counts["conflicting_views"] += 1
            counts["unordered_ceiling"] += 3
    return dict(counts=counts, policies=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merit", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = json.dumps(run(args.merit), indent=2, sort_keys=True)+"\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(result, encoding="utf8")
    print(result, end="")
