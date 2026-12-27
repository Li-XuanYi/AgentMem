"""Isolated training tools. Only opaque command numbers and one terminal bit escape."""

from collections import deque
import random
import sqlite3


class Database:
    """An uncommitted SQLite job. Each nested scope uses the same local name."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.executescript("""
            create table current(value integer);
            insert into current values(0);
            create table decisions(chosen integer);
            savepoint initial;
        """)

    def reset(self):
        self.db.rollback()
        self.db.execute("savepoint initial")

    def write(self, x):
        self.db.execute("update current set value=?", (x,))

    def read(self):
        return self.db.execute("select value from current").fetchone()[0]

    def step(self, kind):
        if kind == "capture":
            self.db.execute("savepoint local_frame")
        elif kind in ("undo", "accept"):
            try:
                if kind == "undo":
                    self.db.execute("rollback to local_frame")
                self.db.execute("release local_frame")
            except sqlite3.OperationalError as exc:
                if "no such savepoint" not in str(exc):
                    raise
        else:
            raise ValueError(kind)

    def choose(self, value):
        self.db.execute("insert into decisions values(?)", (value,))
        return self.db.execute(
            "select chosen=value from decisions,current").fetchone()[0]

    def close(self):
        self.db.close()


class Inbox:
    """A second tool with a queue, reversal, erasure and delayed recoding."""

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.value = 0
        self.q = deque()

    def write(self, x):
        self.value = x

    def read(self):
        return self.value

    def step(self, kind):
        if kind == "capture":
            self.q.append(self.value)
        elif kind in ("undo", "accept"):
            if self.q:
                x = self.q.popleft()
                if kind == "undo":
                    self.write(x)
        elif kind == "reverse":
            self.q.reverse()
        elif kind == "erase":
            self.q.clear()
        elif kind == "rename":
            self.q = deque((x+1) % self.n for x in self.q)
        elif kind == "blend":
            if len(self.q) > 1:
                self.q[0] = (self.q[0]+self.q[1]) % self.n
        else:
            raise ValueError(kind)

    def choose(self, value):
        return int(self.value == value)

    def close(self):
        pass


class Tools:
    """A fresh job per play. There is no intermediate observation."""

    def __init__(self, seed=19, mixed=False, blend=False):
        rng = random.Random(seed)
        self.sizes = (2, 3 if mixed else 2)
        self.db = (Database(), Inbox(3) if mixed else Database())
        self.targets = [(x, y) for x in range(self.sizes[0]) for y in range(self.sizes[1])]
        self.events = [("set", pair) for pair in self.targets]
        for i in range(2):
            self.events.extend((kind, i) for kind in ("capture", "undo", "accept", "advance"))
        if mixed:
            self.events.extend((kind, 1) for kind in ("reverse", "erase", "rename"))
            if blend:
                self.events.append(("blend", 1))
        self.events.append(("couple", 0))
        rng.shuffle(self.targets)
        rng.shuffle(self.events)
        self.count = self.steps = 0

    def key(self, name, arg):
        return self.events.index((name, arg))

    def play(self, word, action):
        for t in self.db:
            t.reset()
        self.count += 1
        self.steps += len(word)
        for token in word:
            kind, i = self.events[token]
            if kind == "set":
                for t, x in zip(self.db, i, strict=True):
                    t.write(x)
            elif kind == "advance":
                t = self.db[i]
                t.write((t.read()+1) % self.sizes[i])
            elif kind == "couple":
                self.db[0].write((self.db[0].read()+self.db[1].read()) % self.sizes[0])
            else:
                self.db[i].step(kind)
        # Actually execute both choices. Release only joint success.
        x, y = self.targets[action]
        return self.db[0].choose(x) * self.db[1].choose(y)

    def close(self):
        for t in self.db:
            t.close()
