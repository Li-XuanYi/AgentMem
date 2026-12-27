"""One transaction per trace. Only its COMMIT result is a task label."""

import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager


_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE parent (id TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE child (
    id TEXT PRIMARY KEY,
    pid TEXT NOT NULL REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED
) WITHOUT ROWID;
CREATE INDEX child_parent ON child(pid);
BEGIN;
"""

_SQL = {
    0: "INSERT OR IGNORE INTO parent VALUES (?)",
    1: "DELETE FROM parent WHERE id = ?",
    2: "INSERT INTO child VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET pid = excluded.pid",
    3: "DELETE FROM child WHERE id = ?",
    4: "SAVEPOINT s",
    5: "ROLLBACK TO s",
    6: "RELEASE s",
    7: "INSERT OR IGNORE INTO child VALUES (?, ?)",
}


@contextmanager
def stepper():
    """Yield (step, commit) for one episode. A failed commit is terminal too."""
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.executescript(_SCHEMA)
        if db.execute("PRAGMA foreign_keys").fetchone() != (1,):
            raise RuntimeError("SQLite foreign key enforcement is unavailable")
        finished = False

        def step(event: tuple[int, ...]) -> None:
            if finished:
                raise RuntimeError("Transaction already decided")
            op, *names = event
            if op not in _SQL:
                raise ValueError(f"Unknown event opcode {op}")
            # Anonymous integers may exceed SQLite's signed 64-bit range.
            db.execute(_SQL[op], tuple(map(hex, names)))

        def commit() -> int:
            nonlocal finished
            if finished:
                raise RuntimeError("Transaction already decided")
            finished = True
            try:
                db.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                    raise
                return 0
            return 1

        yield step, commit


def decide(events: Iterable[tuple[int, ...]]) -> int:
    """Return 1 for success and 0 for a deferred foreign key violation.

    Malformed events and invalid savepoint operations raise at their source.
    """
    with stepper() as (step, commit):
        for event in events:
            step(event)
        return commit()
