"""The policy boundary. Only the harness sees the live simulator or rewards."""

import json


def packet(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")


def classify(request, order):
    """The paired experiment has one item per order, no concurrent writers."""
    if not isinstance(order, dict) or order.get("order_id") != request["order_id"]:
        return "unknown"
    if order.get("status") == "delivered":
        return "open"
    if (order.get("status") == "exchange requested"
            and len(request["item_ids"]) == len(request["new_item_ids"]) == 1
            and order.get("exchange_items") == request["item_ids"]
            and order.get("exchange_new_items") == request["new_item_ids"]
            and order.get("exchange_payment_method_id") == request["payment_method_id"]):
        return "accepted"
    return "unknown"


def observe(event):
    """Classify an already approved request at a single write boundary."""
    kind = event["kind"]
    if kind == "approved":
        return "P"
    if kind == "withdrawn_before_dispatch":
        return "R"
    if kind == "dispatched":
        receipt = event.get("receipt")
        if (isinstance(receipt, dict) and event.get("call_id")
                and receipt.get("call_id") == event["call_id"]
                and classify(event["request"], receipt.get("result")) == "accepted"):
            return "D"
        return "U"
    raise ValueError("unexpected event")


def write(event, candidates, budget, method, program):
    """Persist both payloads and the code. No free order key at resume time."""
    if event["request"]["order_id"] == event["other"]["order_id"]:
        raise ValueError("batch items on one order before using the two-order adapter")
    symbol = observe(event)
    if method in ("compiled", "min_codes"):
        code = program.select(symbol, candidates)
    elif method == "ledger":
        code = {"D": 0, "R": 0, "P": 1, "U": 2}[symbol]
    elif method == "lookup_only":
        code = 2
    elif method == "recent_only":
        code = 0
    elif method == "approval":
        code = int(symbol != "R")
    else:
        raise ValueError(method)
    if code not in candidates or code is None:
        return None
    memory = packet([event["request"], event["other"], code])
    return memory if len(memory) <= budget else None


def resume(memory, method, program, lookup):
    """Return proposed actions and an abstention flag for the first order."""
    if memory is None:
        return None
    first, second, code = json.loads(memory)

    def read(ref):
        if not lookup:
            return "unknown"
        return classify(first, lookup(ref))

    ref = first["order_id"]
    if method in ("compiled", "min_codes"):
        action = program.resume(code, [ref], read)
    elif code == 2:
        action = {"accepted": 0, "open": 1}.get(read(ref))
    else:
        action = code
    # An unresolved first order cannot block an independent approved second one.
    return ([first, second] if action == 1 else [second]), action not in (0, 1)
