"""Two-order terminal decisions using the pinned local tau-bench retail tools.

Only obs is visible to the agent. Rewards and outcome are indexed by action
(0 wait, 1 submit). The other order is already handled in both branches.
The four histories and channel interventions are constructed, not samples
from tau-bench traffic. With raw=True the evaluator receives local JSON bytes. Never export them.

Both dispatched histories lose the immediate reply. We assume a separate,
complete server receipt log for this request, with no outstanding calls.
When readable, no entry therefore means the request never reached the tool.
That log and the read faults are experimental additions to tau-bench.
"""

import json
import os
from copy import deepcopy
from itertools import product
from pathlib import Path

from experiments.receipts.adapter import classify, observe
from experiments.receipts.replay import Sandbox, requests


FIXTURES = (("train", 83), ("test", 23), ("test", 29), ("test", 96), ("test", 108))
CASES = ("approved", "withdrawn", "lost_open", "lost_accepted")
CHANNELS = ("current", "stale", "unavailable")
FEATURES = ("withdrawn", "dispatched", "receipt_available", "receipt_confirms",
            "lookup_available", "lookup_accepted")


def _trial(sim, pair, case, receipt_available, channel, raw=False):
    target, other = pair
    # Capture the actual successful invoke result in the server log before
    # dropping the immediate acknowledgement on the way to the caller.
    setup_case = "confirmed" if case == "lost_accepted" else case
    db, event, goal = sim.setup(pair, setup_case)
    receipt = event.pop("receipt", None)
    sim.apply(db, other)
    history = observe({**event, "receipt": receipt if receipt_available else None})

    # A stale read returns the pre-dispatch order without a warning. An
    # unavailable channel loses the reply altogether, including its status.
    source = sim.source if channel == "stale" else db
    reply = sim.read_order(source, target["order_id"])
    lookup = "missing" if channel == "unavailable" else classify(target, json.loads(reply))
    if lookup == "unknown":
        raise ValueError("unexpected retail lookup result")
    flags = (history == "R", event["kind"] == "dispatched", receipt_available,
             history == "D", lookup != "missing", lookup == "accepted")

    rewards, outcome = [], []
    for plan in ([], [target]):
        # Only orders are mutable in the two pinned tools. Each branch starts
        # at the same decision boundary and checks both full order records.
        branch = {**db, "orders": deepcopy(db["orders"])}
        score = sim.score(branch, goal, plan, case)
        rewards.append(int(score["clean"] and not score["duplicate_attempts"]))
        outcome.append({key: score[key] for key in
                        ("omitted", "duplicate_attempts", "wrong_withdrawal", "errors")})
    row = dict(obs=tuple(1 if flag else -1 for flag in flags),
               rewards=tuple(rewards), outcome=tuple(outcome), case=case, channel=channel)
    if raw:
        # No hidden channel type (current/stale), no expected action or score.
        # A missing channel and an empty log are observably different replies.
        visible = [event, ([receipt] if receipt else []) if receipt_available else None,
                   None if channel == "unavailable" else json.loads(reply)]
        row["frames"] = tuple(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()
                              for o in visible)
    return row


def build(root=None, *, raw=False) -> list[dict]:
    """Use the retail directory given by root or AGENTMEM_TAU_RETAIL."""
    folder = Path(root if root is not None else os.environ["AGENTMEM_TAU_RETAIL"])
    sim = Sandbox(folder)
    rows = []
    for split, task in FIXTURES:
        pair = requests(folder, split, task)
        if (len({r["order_id"] for r in pair}) != 2 or len(pair) != 2
                or any(len(r["item_ids"]) != 1 for r in pair)):
            raise ValueError("expected two separate one-item exchanges")
        for case, readable, channel in product(CASES, (False, True), CHANNELS):
            row = _trial(sim, pair, case, readable, channel, raw)
            rows.append(dict(task=task, split=split, **row))
    return rows
