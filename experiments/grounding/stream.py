"""Only the visible conversation and current proposal cross this boundary."""

from collections import defaultdict
from dataclasses import dataclass
import json
import re
import zlib

from .basis import Event, compact, read
from .sandbox import calls


def size(x):
    return len(zlib.compress(json.dumps(x, separators=(",", ":")).encode(), 9))


def leaves(x, path=()):
    if isinstance(x, list):
        for i, y in enumerate(x):
            yield from leaves(y, path + (i,))
    elif isinstance(x, dict):
        for name, y in x.items():
            yield from leaves(y, path + (name,))
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        yield path, x


def shape(path):
    return ".".join(k if isinstance(k, str) else "[]" for k in path)


def maps(obj, path=()):
    if isinstance(obj, dict):
        if len(obj) > 1 and all(isinstance(v, dict) for v in obj.values()):
            if set.intersection(*(set(row) for row in obj.values())):
                yield path, obj
        for k, v in obj.items():
            yield from maps(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from maps(v, path + (i,))


def tokens(value):
    return " " + " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(value).lower())) + " "


@dataclass(frozen=True)
class Slot:
    call: int
    path: tuple
    role: str
    keys: tuple
    original: int
    evidence: tuple
    full: tuple  # evaluation only
    table_turn: int
    turn: int


class Table:
    def __init__(self, turn, path, rows):
        self.turn, self.path, self.keys = turn, path, tuple(rows)
        dictionary = defaultdict(int)
        for i, (key, row) in enumerate(rows.items()):
            for p, x in leaves(row):
                val = tokens(x)
                if val.strip() and str(x) != key:
                    dtype = "s" if isinstance(x, str) else "n"
                    dictionary[(shape(p), dtype, val)] |= 1 << i
        self.words = [(*k, mask) for k, mask in sorted(dictionary.items())
                      if mask != (1 << len(rows)) - 1]
        self.mem, self.full = [], []
        self.count = 0

    def state(self):
        return self.turn, self.path, self.keys, self.words, self.mem, self.count

    def observe(self, turn, speaker, text):
        masks = defaultdict(int)
        for field, dtype, value, mask in self.words:
            if value in text:
                masks[speaker + "/" + dtype + "/" + field] |= mask
        batch = []
        for ch, mask in sorted(masks.items()):
            batch.append(Event(self.count, ch, mask, (self.turn, turn)))
            self.count += 1
        if batch:
            self.full.extend(batch)
            self.mem = compact(self.mem + batch, len(self.keys), 1)


def scan(trace):
    tables, out = [], []
    high, ordinal, high_full = 0, 0, 0
    for turn, msg in enumerate(trace):
        for _, name, args in calls([msg]):
            if name != "think":
                for path, x in leaves(args):
                    for t in reversed(tables):
                        if str(x) in t.keys:
                            out.append(Slot(ordinal, path, t.path + ":" + shape(path),
                                            t.keys, t.keys.index(str(x)), tuple(t.mem),
                                            tuple(t.full), t.turn, turn))
                            break
            ordinal += 1
        content = msg.get("content")
        if not content:
            continue
        if msg["role"] == "tool":
            try:
                doc = json.loads(content)
            except (ValueError, TypeError):
                continue
            for p, rows in maps(doc):
                tables.append(Table(turn, str(msg.get("name")) + "/" + shape(p), rows))
        elif msg["role"] in ("assistant", "user") and not msg.get("tool_calls"):
            text = tokens(str(content).split("<antml:")[0])
            for t in tables:
                t.observe(turn, msg["role"], text)
        if tables:
            state = [t.state() for t in tables]
            high = max(high, size((turn, ordinal, state)))
            high_full = max(high_full, size((turn, ordinal,
                            [s[:4] + (t.full, t.count) for s, t in zip(state, tables)])))
    return out, high, high_full


def facts(events, i, j, budget=1):
    """Predicates supporting j over i. The last-source test is conditional."""
    groups = defaultdict(set)
    for ch in {e.channel for e in events}:
        who, dtype, field = ch.split("/", 2)
        for tag in (who, who + "/" + dtype, ch):
            groups[tag].add(ch)
    top = {tag: read(events, channels, i, j) for tag, channels in groups.items()}
    result = set()
    for tag, event in top.items():
        if not event:
            continue
        favored = bool(event.mask & (1 << j))
        if favored:
            result.add(tag)
        if budget:
            # Learn which *other* probe should select the source to remove.
            # Record only a genuine fallback, never a vacuous unchanged event.
            earlier = read(events, groups[tag], i, j, [event.sources[-1]])
            if earlier and earlier.mask & (1 << j):
                for control, witness in top.items():
                    if witness and witness.sources[-1] == event.sources[-1]:
                        op = "retain" if favored else "recover"
                        result.add(f"{op}({tag}|{control})")
    return frozenset(result)
