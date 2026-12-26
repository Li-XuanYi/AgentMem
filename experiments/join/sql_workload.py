"""Two-bin order fulfillment in a fresh in-memory SQLite database.

Each bin holds at most one parcel. Six independent fair bits choose tools:
receive into bin 0/1, remove from bin 0/1, inspect/restock bin 0, transfer
from bin 0/1 to the other if vacant, inspect/restock bin 1, then verify/swap
the bin labels. An inspection never changes stock. The terminal action tries
to dispatch from bin 0 (-1) or bin 1 (+1). If both bins are empty, both
actions fail; if both are occupied, both succeed.

Only the environment and validation code use table(). The learner observes
the chosen tools and the reward of the action actually taken.
"""

import sqlite3
from contextlib import closing
from itertools import product


_EVENTS = (
    ("INSERT OR IGNORE INTO stock VALUES (0)", "INSERT OR IGNORE INTO stock VALUES (1)"),
    ("DELETE FROM stock WHERE bin = 0", "DELETE FROM stock WHERE bin = 1"),
    ("SELECT bin FROM stock WHERE bin = 0", "INSERT OR IGNORE INTO stock VALUES (0)"),
    ("UPDATE OR IGNORE stock SET bin = 1 WHERE bin = 0",
     "UPDATE OR IGNORE stock SET bin = 0 WHERE bin = 1"),
    ("SELECT bin FROM stock WHERE bin = 1", "INSERT OR IGNORE INTO stock VALUES (1)"),
    # Swapping two occupied bins leaves the set of available bins unchanged.
    ("SELECT count(*) FROM stock",
     "UPDATE stock SET bin = 1 - bin WHERE (SELECT count(*) FROM stock) = 1"),
)


def run(word: tuple[int, ...], action: int) -> int:
    """Execute all six tools and score the dispatch by its SQL postcondition."""
    if len(word) != len(_EVENTS) or any(bit not in (0, 1) for bit in word):
        raise ValueError("word must contain six bits")
    if action not in (-1, 1):
        raise ValueError("action must be -1 or +1")
    with closing(sqlite3.connect(":memory:")) as db, db:
        db.execute("CREATE TABLE stock (bin INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE shipment (source INTEGER PRIMARY KEY)")
        for choices, bit in zip(_EVENTS, word):
            db.execute(choices[bit]).fetchall()
        source = 0 if action == -1 else 1
        db.execute("INSERT INTO shipment SELECT bin FROM stock WHERE bin = ?", (source,))
        db.execute("DELETE FROM stock WHERE bin IN (SELECT source FROM shipment)")
        success = db.execute(
            "SELECT EXISTS (SELECT 1 FROM shipment WHERE source = ?) "
            "AND NOT EXISTS (SELECT 1 FROM stock WHERE bin = ?)", (source, source)
        ).fetchone()[0]
        return 1 if success else -1


def table() -> dict[tuple[int, ...], tuple[int, int]]:
    """Enumerate the environment, with rewards ordered by action (-1, +1)."""
    return {w: (run(w, -1), run(w, 1)) for w in product((0, 1), repeat=len(_EVENTS))}


if __name__ == "__main__":
    rewards = table()
    successes = sum(max(pair) == 1 for pair in rewards.values())
    print(f"Optimal success: {successes}/{len(rewards)} ({successes / len(rewards):.3%})")
