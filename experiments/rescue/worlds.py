"""Two instrumented sandboxes. Only case roots, wire events and a terminal bit
per tested plan cross the boundary. Opaque IDs are local to an episode.
"""

from itertools import product
import json
import os
from pathlib import Path
import random
import sqlite3

from experiments.receipts.replay import Sandbox, requests
from experiments.switches.retail_env import FIXTURES
from .synth import Case


def merge(streams, rng, filler):
    streams = [list(s) for s in streams]
    out = []
    while any(streams):
        i = rng.choice([i for i, seq in enumerate(streams) if seq])
        out.append(streams[i].pop(0))
    for k in range(filler):
        # Off-task edges and disconnected replies. No operation code reserved
        # solely for padding. They share opcodes, not handles, with the job.
        op, args = rng.choice(out)
        out.insert(rng.randrange(len(out)+1), (op, tuple(
            10**15+10*k+j for j in range(len(args)))))
    return tuple(out)


def retail(split="test", seed=29, filler=0, fault=False, trial=None, mixed=False):
    """Instrument a confirmed request with an anonymous async routing envelope.

    Final lookup is normal, pre-change or absent. Pre-change and normal open
    have identical envelopes. Two successful callbacks are not two submissions.
    The routing envelope and simulated read faults are additions to tau-bench.
    """
    root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
    sim = Sandbox(root)
    rng = random.Random(seed)
    rows = []
    kinds = ("pending", "retracted", "committed", "reapproved")
    for subset, task in FIXTURES:
        if split != subset:
            continue
        pair = requests(root, split, task)
        for states in product(kinds, repeat=2):
            db, goal = sim.fresh(pair), sim.fresh(pair)
            for req, status in zip(pair, states):
                if status == "committed":
                    receipt = sim.apply(db, req)
                    assert receipt["order_id"] == req["order_id"]
                if status != "retracted":
                    sim.apply(goal, req)
            def judge(action):
                branch = sim.fresh(pair)
                for req, status in zip(pair, states):
                    if status == "committed":
                        sim.apply(branch, req)
                score = sim.score(branch, goal["orders"], [q for q, a in zip(pair, action) if a],
                                  "withdrawn" if "retracted" in states else "approved")
                return int(score["clean"] and not score["duplicate_attempts"])
            channels = ("absent", "current") if split == "train" else ("stale",)
            options = product(channels, repeat=2) if mixed else [(c, c) for c in channels]
            for available in options:
                handles = rng.sample(range(1, 2**43), 10)
                roots = tuple(handles[:2])
                streams = []
                for i, (req, status) in enumerate(zip(pair, states)):
                    root_id, call, job = roots[i], handles[2+i], handles[4+i]
                    other = handles[6+i]
                    seq = [(71, (root_id,))]
                    if status in ("retracted", "reapproved"):
                        seq.append((16, (root_id,)))
                        if status == "reapproved":
                            seq.append((71, (root_id,)))
                    # Issuing work does not imply acceptance. Non-accepted
                    # cases have no in-flight operations at the decision cut.
                    if status != "retracted":
                        seq.extend([(38, (call, root_id)), (52, (call, job))])
                        if status == "committed" and not fault:
                            seq.append((93, (job,)))
                        if split == "test" and status == "committed" and not fault:
                            seq.append((93, (job,)))
                    # An unrelated receipt has the same shape as a real one.
                    seq.append((93, (other,)))
                    channel = available[i]
                    if channel != "absent":
                        source = sim.source if channel == "stale" else db
                        reply = json.loads(sim.read_order(source, req["order_id"]))
                        seq.append((87 if reply["status"] == "delivered" else 88, (root_id,)))
                    streams.append(seq)
                events = merge(streams, rng, filler)
                plans = product((0, 1), repeat=2)
                if callable(trial):
                    action = trial(roots, events)
                    if action is None:
                        continue
                    return judge(action)
                if trial is not None:
                    plans = [trial.choice(list(plans))]
                bits = {a: judge(a) for a in plans}
                rows.append(Case(roots, events, bits))
    if callable(trial):
        raise ValueError("no fresh matching pair")
    return rows


def sqlite_cases(width=2, seed=1, count=36, filler=0, trial=None):
    """Pending table builds. A single SQLite transaction checks its resulting rows.

    A locally created build can be rolled back, or published via a chain of
    handles. No event opcode, position or parameter direction matches retail.
    """
    rng = random.Random(seed)
    out = []
    db = sqlite3.connect(":memory:")
    db.execute("create table catalog (id integer primary key)")
    try:
        for k in range(count):
            tokens = rng.sample(range(1, 2**43), width*5)
            roots = tuple(tokens[:width])
            db.execute("delete from catalog")
            desired, streams = set(), []
            for i, root in enumerate(roots):
                a, b, c, d = tokens[width+4*i:width+4*i+4]
                status = rng.randrange(4)
                seq = [(9, (root,)), (11, (root, a)), (34, (b, a)), (12, (b, c))]
                if status in (0, 1):
                    db.execute("insert into catalog values (?)", (root,))
                    seq.append((29, (c,)))
                if status == 1:
                    db.execute("delete from catalog where id=?", (root,))
                    seq.append((8, (root,)))
                if status == 2:
                    seq.append((60, (root,)))
                else:
                    desired.add(root)
                seq.append((29, (d,)))
                streams.append(seq)
            bits = {}
            plans = product((0, 1), repeat=width)
            if trial is not None:
                plans = [trial.choice(list(plans))]
            for plan in plans:
                db.execute("savepoint trial")
                try:
                    db.executemany("insert into catalog values (?)",
                                   [(i,) for i, bit in zip(roots, plan) if bit])
                    bits[plan] = int({r[0] for r in db.execute("select id from catalog")} == desired)
                except sqlite3.IntegrityError:
                    bits[plan] = 0
                finally:
                    db.execute("rollback to trial")
                    db.execute("release trial")
            out.append(Case(roots, merge(streams, rng, filler), bits))
    finally:
        db.close()
    return out
