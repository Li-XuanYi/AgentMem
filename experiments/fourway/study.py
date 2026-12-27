"""Offline four-way preflight using the pinned retail tools and data."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from experiments.grounding.sandbox import DIGESTS, load


RELEASE = "59a200c6d575d595120f1cb70fea53cef0632f6b"
CACHE = Path(__file__).resolve().parents[2] / ".aris"
RETAIL = CACHE / "grounding-59a200c"
LOOKUP = CACHE / "xlc-audit/tools/get_order_details.py"
LOOKUP_HASH = "ca6c23cc89c1e981251b9adb1e6d705e364ff942aee986b12335b36e94281056"
DATA_HASHES = {
    "users": "6f4fd104cc5e80b92166c4035315c31532c6cea52a90dcdf18425ee7f87c2b82",
    "orders": "2598a12586d28f2d6bd16bc86f4c800029b6af18e0abb5c475ef5c869c11ced1",
}
SUBMIT = "return_delivered_order_items"
POLICIES = ("ledger-v1", "lookup-v1")


def fixture(root, lookup):
    db = {}
    for name, digest in DATA_HASHES.items():
        raw = (root / "data" / (name + ".json")).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"unsupported retail data: {name}")
        db[name] = json.loads(raw)
    submit = load(root / "tools" / (SUBMIT + ".py"), DIGESTS[SUBMIT])
    return db, load(lookup, LOOKUP_HASH), submit


def select_pair(db):
    """Require unique same-owner pair with simple, unambiguous refunds."""
    pairs = []
    for uid, user in db["users"].items():
        eligible = []
        for oid in sorted(set(user["orders"])):
            row = db["orders"][oid]
            if (row["user_id"] == uid and row["order_id"] == oid
                    and row["status"] == "delivered" and len(row["items"]) == 1
                    and len(row["payment_history"]) == 1
                    and row["payment_history"][0]["payment_method_id"] in user["payment_methods"]):
                eligible.append(oid)
        pairs.extend(combinations(eligible, 2))
    if len(pairs) != 1:
        raise ValueError(f"expected one eligible same-owner pair, got {len(pairs)}")
    return pairs[0]


def authorization(order):
    return dict(order_id=order["order_id"], item_ids=[order["items"][0]["item_id"]],
                payment_method_id=order["payment_history"][0]["payment_method_id"])


def mark_expected(db, request):
    """Independent expected transition for a single authorized return."""
    db["orders"][request["order_id"]].update(
        status="return requested", return_items=request["item_ids"],
        return_payment_method_id=request["payment_method_id"])


def seal(approved, initial_status, response, attempted_id, policy):
    memory = dict(policy=policy, approved=approved)
    if policy == "ledger-v1":
        status = initial_status.copy()
        if not response.startswith("Error:"):
            receipt = json.loads(response)
            if receipt["order_id"] != attempted_id:
                raise ValueError("receipt is for a different order")
            status[attempted_id] = receipt["status"]
        # A rejected return leaves the last confirmed order status intact.
        memory["status"] = status
    return json.dumps(memory, separators=(",", ":")).encode()


def decide(memory, target, read_order):
    state = json.loads(memory)
    if state["policy"] == "lookup-v1":
        status = json.loads(read_order(target))["status"]
    elif state["policy"] == "ledger-v1":
        status = state["status"][target]
    else:
        raise ValueError("unknown policy")
    return state["approved"][target] if status == "delivered" else None


def resume(snapshot, memory, target, approved, query, submit):
    db = json.loads(snapshot)
    reads = []

    def read_order(oid):
        reads.append(oid)
        return query(db, oid)

    action = decide(memory, target, read_order)
    response = submit(db, **action) if action is not None else None
    expected = json.loads(snapshot)
    required = expected["orders"][target]["status"] == "delivered"
    if required:
        mark_expected(expected, approved[target])
    valid = action == (approved[target] if required else None)
    if action is not None:
        valid &= (not response.startswith("Error:")
                  and json.loads(response) == expected["orders"][target])
    valid &= db == expected and all(oid == target for oid in reads)
    return dict(action="skip" if action is None else "submit", reads=len(reads),
                memory_bytes=len(memory), passed=valid)


def run(root=RETAIL, lookup=LOOKUP):
    db, query, submit = fixture(root, lookup)
    a, b = select_pair(db)
    orders = [json.loads(query(db, oid)) for oid in (a, b)]
    approved = {row["order_id"]: authorization(row) for row in orders}
    initial_status = {row["order_id"]: row["status"] for row in orders}
    initial = json.dumps(db)
    rows = []
    for duplicate_item in (False, True):
        attempt = approved[a].copy()
        if duplicate_item:
            attempt["item_ids"] = attempt["item_ids"] * 2
        world = json.loads(initial)
        response = submit(world, **attempt)
        replay = json.loads(initial)
        if submit(replay, **attempt) != response or replay != world:
            raise ValueError("identical inputs did not replay identically")
        expected = json.loads(initial)
        if duplicate_item:
            if response != "Error: some item not found":
                raise ValueError("native item-count rejection missing")
        else:
            mark_expected(expected, approved[a])
            if json.loads(response) != expected["orders"][a]:
                raise ValueError("native acceptance missing")
        if world != expected:
            raise ValueError("unexpected prefix side effect")

        snapshot = json.dumps(world)
        memories = {p: seal(approved, initial_status, response, a, p) for p in POLICIES}
        for request, target in (("Q1", a), ("Q2", b)):
            row = dict(first_A="rejected" if duplicate_item else "accepted", request=request)
            for policy, memory in memories.items():
                row[policy] = resume(snapshot, memory, target, approved, query, submit)
            rows.append(row)
    return dict(release=RELEASE, eligible_pairs=1, identical_input_replays=2,
                changed_argument="item_ids multiplicity", strict_prefix_fork=False, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--retail", type=Path, default=RETAIL)
    cli.add_argument("--lookup", type=Path, default=LOOKUP)
    cli.add_argument("--save", action="store_true", help="update audit.json")
    args = cli.parse_args()
    report = json.dumps(run(args.retail, args.lookup), indent=2)
    if args.save:
        Path(__file__).with_name("audit.json").write_text(report + "\n", encoding="utf-8", newline="\n")
    print(report)
