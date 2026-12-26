"""Synthetic SQLite picking orders with two sequential tools and a late receipt.

Run with python experiments/recode/workload.py. Only the simulator sees order
keys and old assignments. The recoder carries one sign across tool calls.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
import sys


def setup(db):
    # Eight equally likely order sizes. Sufficient stock proposes a service.
    # A signed check rewards agreement with the route's service requirement.
    db.executescript("""
        CREATE TABLE inventory(warehouse INTEGER PRIMARY KEY, current_stock INT,
                               changed_stock INT, legacy_stock INT, heldout_stock INT);
        INSERT INTO inventory VALUES
            (0,8,6,7,3), (1,1,3,2,7), (2,6,5,7,2), (3,3,5,2,6);
        CREATE TABLE routes(route INTEGER PRIMARY KEY, signature INT, chilled INT);
        INSERT INTO routes VALUES (0,1,0), (1,1,1), (2,0,1), (3,0,0);
        CREATE TABLE orders(id INTEGER PRIMARY KEY, warehouse INT, route INT);
        INSERT INTO orders(warehouse,route)
            SELECT warehouse,route FROM inventory CROSS JOIN routes ORDER BY 1,2;
        CREATE TABLE sizes(units INTEGER PRIMARY KEY);
        INSERT INTO sizes VALUES (1),(2),(3),(4),(5),(6),(7),(8);
        CREATE VIEW checks AS
            SELECT id, units,
                2*((current_stock>=units)=signature)-1 AS signature_ok,
                2*((current_stock>=units)=chilled)-1 AS chilled_ok,
                2*((changed_stock>=units)=signature)-1 AS changed_signature,
                2*((changed_stock>=units)=chilled)-1 AS changed_chilled,
                2*((legacy_stock>=units)=(signature OR chilled))-1 AS legacy,
                2*((heldout_stock>=units)=(signature OR chilled))-1 AS heldout
            FROM orders JOIN inventory USING(warehouse)
                        JOIN routes USING(route) CROSS JOIN sizes;
    """)


def calibrate(db):
    words = list(db.execute("SELECT warehouse,route FROM orders ORDER BY id"))
    checks = db.execute("""
        SELECT avg(signature_ok),avg(chilled_ok),avg(changed_signature),
               avg(changed_chilled),avg(legacy),avg(heldout)
        FROM checks GROUP BY id ORDER BY id
    """)
    sig, cold, shifted_sig, shifted_cold, legacy, heldout = map(list, zip(*checks))
    return words, [sig, cold], [shifted_sig, shifted_cold], legacy, heldout


def recode(bit, plan, read, reveal, coin):
    # The first tool result goes directly into the update and expires there.
    bit = plan.step(bit, 0, read("warehouse"), None, coin())
    query = reveal(2)
    bit = plan.step(bit, 1, read("route"), query, coin())
    return query, bit


def evaluate(db, plan, words, goals, actual, cohort, mu, n, seed):
    # The evaluator owns the common environment, oracle and baseline states.
    # Under uniform strata the L2 projection of each goal on route is its
    # within-route mean. It does not have access to the early warehouse.
    proxy = [
        [sum(g[k] for k, (_, j) in enumerate(words) if j == route) / 4
         for route in range(4)] for g in goals
    ]
    env, coins = random.Random(seed), random.Random(seed + 1)
    counts = [0, 0]
    totals = [dict(one_bit=0.0, keep_assignment=0.0, full_log=0.0) for _ in goals]
    receipt_sql = {
        "legacy": "SELECT ? * legacy FROM checks WHERE id=? AND units=?",
        "heldout": "SELECT ? * heldout FROM checks WHERE id=? AND units=?",
    }[cohort]
    tools = {"warehouse": "SELECT warehouse FROM orders WHERE id=?",
             "route": "SELECT route FROM orders WHERE id=?"}

    for k, (_, route) in enumerate(words):
        def read(field):
            return db.execute(tools[field], (k + 1,)).fetchone()[0]

        for _ in range(n):
            assignment = 2 * env.randrange(2) - 1
            q, bit = recode(assignment, plan, read, env.randrange, coins.random)
            y, = db.execute(receipt_sql, (assignment, k + 1, env.randint(1, 8))).fetchone()
            counts[q] += 1
            totals[q]["one_bit"] += bit * y / plan.gain
            totals[q]["keep_assignment"] += assignment * y * proxy[q][route]
            totals[q]["full_log"] += assignment * y * actual[q][k]

    def target(g):
        return sum(x * y for x, y in zip(g, mu)) / len(words)

    results = []
    for q, name in enumerate(("signature", "chilled")):
        truth = target(actual[q])
        estimates = {key: total / counts[q] for key, total in totals[q].items()}
        results.append(dict(
            query=name, count=counts[q], target=truth, estimates=estimates,
            absolute_error={key: abs(v - truth) for key, v in estimates.items()},
            calibration_bias=target(goals[q]) - truth,
        ))
    return results


def run(n=4096, seed=47):
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from agentmem.recode import compile_plan

    with closing(sqlite3.connect(":memory:")) as db:
        setup(db)
        words, goals, changed, legacy, heldout = calibrate(db)
        plan = compile_plan(words, goals, reveal=1)
        cases = {}
        for name, cohort, mu, actual in (
            ("matched", "legacy", legacy, goals),
            ("heldout", "heldout", heldout, goals),
            ("calibration_drift", "heldout", heldout, changed),
        ):
            # Replay heldout draws under drift to isolate stale calibration.
            cases[name] = evaluate(db, plan, words, goals, actual, cohort, mu, n, seed)
        return dict(workload="synthetic_sqlite_picking", seed=seed, samples_per_cell=n,
                    gain=plan.gain, words=words, calibrated_goals=goals, changed_goals=changed,
                    response_means=dict(legacy=legacy, heldout=heldout), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-cell", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    if args.samples_per_cell < 1:
        parser.error("--samples-per-cell must be positive")
    print(json.dumps(run(args.samples_per_cell, args.seed), indent=2))
