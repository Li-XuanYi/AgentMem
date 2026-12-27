"""DC-Bench development diagnostic. Fold and reward metadata stay outside the learner."""

import hashlib
import json
from pathlib import Path
import re
import zlib
from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache


DOMAINS = "carousel deskflow gatefold northwind pocketflow railplan retaildesk tabletop".split()


@dataclass(frozen=True)
class Visible:
    menu: tuple
    task: str
    screen: str
    history: tuple


@dataclass(frozen=True)
class Pair:
    fold: int
    x: tuple
    y: tuple
    name: str
    distance: int


def normalize(text):
    return " ".join(re.sub(r"\d+", "#", text.lower()).split())


@lru_cache(maxsize=65536)
def atoms(action, text):
    # Only input text and actions. No names of app-specific fields or attributes.
    out = {"a " + normalize(action)}
    out.update("o " + normalize(line) for line in text.splitlines() if line.strip())
    return frozenset(out)


def partition(pairs):
    groups = {}
    for x in pairs:
        a, b = ("id", x["task_id"]), ("text", x["task"])
        merged = groups.get(a, {a}) | groups.get(b, {b})
        for item in merged:
            groups[item] = merged
    unique = sorted({tuple(sorted(g)) for g in groups.values()})
    folds = {item: i % 5 for i, g in enumerate(unique) for item in g}
    return folds, len(unique)


def load(root, domain):
    def data(kind):
        file = Path(root) / f"{domain}_{kind}.jsonl"
        with file.open(encoding="utf-8") as fp:
            return [json.loads(line) for line in fp]

    items, labels = data("mem"), data("pairs")
    folds, count = partition(labels)
    by_id = {m["pair_id"]: m for m in labels}
    if len(items) != 100 or len({m["pair_id"] for m in items}) != 100 or len(by_id) != 100:
        raise ValueError(f"incomplete release for {domain}")
    output = []
    for record in items:
        name = record["pair_id"]
        meta = by_id[name]
        assert record["task"] == meta["task"]
        assert folds["text", record["task"]] == folds["id", meta["task_id"]]
        menu = tuple(sorted(record["action_set"]))
        histories, rewards = [], []
        for side in ("A", "B"):
            seq = tuple((e["action"], e["text"]) for e in record["arms"][side])
            histories.append(Visible(menu, record["task"], record["decision_text"], seq))
            allowed = set(meta["answers_" + side.lower()])
            assert set(record["answers_" + side.lower()]) == allowed and allowed <= set(menu)
            rewards.append(tuple(int(a in allowed) for a in menu))
        assert not any(a*b for a, b in zip(*rewards))
        output.append(Pair(folds["id", meta["task_id"]], tuple(histories), tuple(rewards),
                           name, min(meta["recall_distance_a"], meta["recall_distance_b"])))
    return output, count


def unique_terms(x):
    return frozenset().union(*(atoms(*step) for step in x.history))


def context(x):
    words = normalize(x.task).split()
    return ({"m " + a for a in x.menu}
            | {"t " + " ".join(words[i:i+2]) for i in range(len(words))}
            | {"s " + normalize(z) for z in x.screen.splitlines() if z.strip()})


def bytesize(v):
    return len(zlib.compress(json.dumps(v, separators=(",", ":")).encode(), 6))


def fingerprints(root):
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(root).glob("*.jsonl")) if p.name.endswith(("_mem.jsonl", "_pairs.jsonl"))}
