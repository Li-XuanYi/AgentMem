"""Two unordered replicas. COMMIT requires equal numbers of marked fields."""

from contextlib import closing
import json
from pathlib import Path
from random import Random
import sqlite3
import argparse

from .archive import equivalence, point, run, symmetric, synthesize, unpack


def slow(bits):
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE fields(side INTEGER, v INTEGER);
            CREATE TABLE actual(n INTEGER PRIMARY KEY);
            CREATE TABLE expected(n INTEGER REFERENCES actual(n) DEFERRABLE INITIALLY DEFERRED);
            BEGIN;
        """)
        db.executemany("INSERT INTO fields VALUES (?,?)", ((i//2, x) for i, x in enumerate(bits)))
        db.execute("INSERT INTO expected SELECT sum(v) FROM fields WHERE side=1")
        db.execute("INSERT INTO actual SELECT sum(v) FROM fields WHERE side=0")
        try:
            db.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                raise
            return 0
        return 1


def compile_readout(labels):
    """Each residual truth table is a state at a given public time."""
    pending, program, widths = [tuple(labels)], [], [1]
    while len(pending[0]) > 1:
        next_layer = {}
        rows = []
        for table in pending:
            n = len(table)//2
            rows.append(tuple(next_layer.setdefault(block, len(next_layer))
                              for block in (table[:n], table[n:])))
        pending = list(next_layer)
        widths.append(len(pending))
        program.append(tuple(rows))
    return tuple(program), tuple(cell[0] for cell in pending), tuple(widths)


def apply(prog, bits):
    layers, answers, _ = prog
    state = 0
    for rows, bit in zip(layers, bits, strict=True):
        state = rows[state][bit]
    return answers[state]


def study(seed=31500):
    rng = Random(seed)
    calls = 0
    labels = []
    for addr in range(16):
        gates = point(unpack(addr, 4))
        for _ in range(1600):
            calls += 1
            bits = unpack(rng.randrange(16), 4)
            action = run(gates, bits)
            correct = int(action == slow(bits))
            if action:
                labels.append(correct)
                break
        else:
            raise ValueError("insufficient observations")
    archive = synthesize(2, labels)
    i, j = archive.obstruction
    p = compile_readout(labels)
    # Independent tight check on single-bit implementability of each state read.
    options = [table for table, _ in symmetric(2) if table[i] != table[j]]
    scores = [int(apply(p, unpack(a, 4)) == slow(unpack(a, 4))) for a in range(16)]
    return dict(jobs=calls, seed=seed, labels=labels, classes=equivalence(labels, 4),
                witness=[unpack(i, 4), unpack(j, 4)], separating_symmetric_bits=len(options),
                widths=p[2], program=p[:2], workspace=(max(p[2])-1).bit_length(),
                archive_bits=(len(set(labels))-1).bit_length(), correct=sum(scores),
                generic_archive_classes=archive.size, audit_jobs=len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), sort_keys=True, indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
