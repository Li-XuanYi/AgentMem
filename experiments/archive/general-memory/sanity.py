"""Reality checks separate from the restricted-window construction. Python 3.10+."""
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import zlib

from pilot import addresses, encode, replay


def snapshots():
    # No existing user database is opened.
    with tempfile.TemporaryDirectory() as home:
        path = str(Path(home) / "example.db")
        with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path)) as reader:
            status = writer.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            assert status == "wal"
            writer.execute("CREATE TABLE slots(id INTEGER PRIMARY KEY, value TEXT)")
            writer.executemany("INSERT INTO slots VALUES(?,?)", [(1, "old A"), (2, "old B")])
            writer.commit()
            reader.execute("BEGIN")
            def scan():
                return [r[0] for r in reader.execute("SELECT value FROM slots ORDER BY id")]
            before = scan()
            writer.execute("UPDATE slots SET value='new A' WHERE id=1")
            writer.commit()
            during = scan()
            reader.rollback()
            after = scan()
            assert before == during == ["old A", "old B"] and after == ["new A", "old B"]
            return [before, during, after]


def storage(kind):
    q, h, k, width = 4, 3, 3, 64
    rng = random.Random(2026)
    blocks = {}
    for p, j in product(addresses(q, h), range(k)):
        if kind == "random":
            raw = rng.randbytes(width)
        else:
            raw = f"Room A. Approved schedule. Slot {j}. Start {rng.randrange(8, 13)}:00.".encode().ljust(width)
        assert len(raw) == width
        blocks[p, j] = int.from_bytes(raw, "big")
    coded = encode(blocks, False)
    # Keys are derivable from public dimensions; no per-task table is kept externally.
    def pack(table, mode):
        notes = "Keep the requested version. Do not change the source."
        header = json.dumps(dict(q=q, h=h, k=k, width=width, version=1, policy=mode,
                                 pinned=notes), separators=(",", ":")).encode()
        return header + b"\n" + zlib.compress(b"".join(table[key].to_bytes(width, "big")
                                                      for key in sorted(table)), level=9)

    def unpack(blob):
        header, stream = blob.split(b"\n", 1)
        cfg = json.loads(header)
        coded_flag = cfg["policy"] == "joint"
        keys = product(addresses(cfg["q"] // (2 if coded_flag else 1), cfg["h"]), range(cfg["k"]))
        w = cfg["width"]
        raw = zlib.decompress(stream)
        return {key: int.from_bytes(raw[i*w:i*w+w], "big") for i, key in enumerate(keys)}

    direct_blob, joint_blob = pack(blocks, "plain"), pack(coded, "joint")
    assert unpack(direct_blob) == blocks
    restored = unpack(joint_blob)
    for p in addresses(q, h):
        result = replay(restored, q, p, lambda addr, j: (1, blocks[addr, j]))
        assert all(result[j] == blocks[p, j] for j in range(k))
    return dict(plain_bytes=len(direct_blob), joint_bytes=len(joint_blob),
                joint_read_bytes_per_path=(q**h - 1) * width)


if __name__ == "__main__":
    assert __debug__, "Do not run with -O"
    print(json.dumps(dict(sqlite_version=sqlite3.sqlite_version, wal_reads=snapshots(),
                          template=storage("template"), random=storage("random")), indent=2))
