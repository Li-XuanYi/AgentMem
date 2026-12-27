"""Replay one order's retries, cancellations and dispatches in SQLite.

Only the terminal audit bit is observable. Every subsequence is a valid replay,
including the empty one. For example, "aaccab" and "aaaccb" both pass even
after any single deletion. Removing the first two events gives "ccab" (fails)
and "accb" (passes).

The reachable database states are absent, pending and shipped, in that order.
Their images under a, b, c are respectively 112, 002, 022 using zero-based
indices. Composition adds only 122 and 222 to these and the identity 012.
"""

import sqlite3
import threading


alphabet: tuple[str, ...] = ("a", "b", "c")

_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE inventory (sku TEXT PRIMARY KEY, available INTEGER CHECK (available >= 0));
INSERT INTO inventory VALUES ('widget', 5);
CREATE TABLE orders (
    request_id TEXT PRIMARY KEY,
    sku TEXT NOT NULL REFERENCES inventory(sku),
    units INTEGER NOT NULL CHECK (units > 0)
);
CREATE TABLE shipments (
    request_id TEXT PRIMARY KEY REFERENCES orders(request_id),
    units INTEGER NOT NULL CHECK (units > 0)
);
CREATE TRIGGER debit_stock AFTER INSERT ON shipments BEGIN
    UPDATE inventory SET available = available - NEW.units
    WHERE sku = (SELECT sku FROM orders WHERE request_id = NEW.request_id);
END;
"""

_EVENTS = {
    "a": """INSERT INTO orders VALUES ('req-42', 'widget', 3)
            ON CONFLICT(request_id) DO NOTHING""",
    "b": """DELETE FROM orders WHERE request_id = 'req-42'
            AND NOT EXISTS (SELECT 1 FROM shipments WHERE request_id = orders.request_id)""",
    "c": """INSERT INTO shipments (request_id, units)
            SELECT request_id, units FROM orders WHERE request_id = 'req-42'
            ON CONFLICT(request_id) DO NOTHING""",
}

_AUDIT = """
SELECT EXISTS (
    SELECT 1 FROM orders AS o
    JOIN shipments AS s ON s.request_id = o.request_id
    JOIN inventory AS i ON i.sku = o.sku
    WHERE o.request_id = 'req-42' AND s.units = o.units AND i.available + s.units = 5
)
"""

_local = threading.local()


def score(word: str) -> int:
    """Run the retained events in order, then roll back even on invalid input."""
    if not hasattr(_local, "db"):
        db = sqlite3.connect(":memory:", isolation_level=None)
        db.executescript(_SCHEMA)
        _local.db = db
    db = _local.db
    db.execute("SAVEPOINT replay")
    try:
        for event in word:
            if event not in _EVENTS:
                raise ValueError(f"Unknown event {event!r}")
            db.execute(_EVENTS[event])
        return db.execute(_AUDIT).fetchone()[0]
    finally:
        db.execute("ROLLBACK TO replay")
        db.execute("RELEASE replay")
