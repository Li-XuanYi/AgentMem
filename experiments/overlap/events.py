"""Replay a masked last-call copy task. No reference plan or checker input."""

import json
import re
import random
import zlib
from dataclasses import dataclass
from pathlib import Path


def symbol(x):
    return isinstance(x, str) and 3 <= len(x.encode("utf8")) <= 96


def literals(obj, path=()):
    if isinstance(obj, list):
        for entry in obj:
            yield from literals(entry, path+("[]",))
    elif isinstance(obj, dict):
        for key, entry in obj.items():
            # Data-valued property names are never added to the persistent schema.
            if not re.fullmatch(r"[a-z_]{1,48}[0-9]?", key):
                if symbol(key):
                    yield path+("@",), key
                key = "*"
            yield from literals(entry, path+(key,))
    elif symbol(obj):
        yield path, obj


def parse(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def source(path):
    return zlib.crc32("/".join(path).encode())


@dataclass
class Probe:
    stream: list
    demand: tuple
    success: bool
    fold: int
    gap: int


def extract(record, fold, names):
    log = record["traj"]
    calls = [(i, call["function"]) for i, msg in enumerate(log)
             for call in (msg.get("tool_calls") or [])]
    if not calls:
        return None
    cut, action = calls[-1]
    stream, last = [], {}
    for i, msg in enumerate(log[:cut]):
        if msg["role"] != "tool":
            continue
        for path, literal in literals(parse(msg.get("content"))):
            route = (msg.get("name") or "?",)+path
            code = source(route)
            if names.setdefault(code, route) != route:
                raise ValueError("path identifier collision")
            stream.append((code, literal))
            last[literal] = i
    # Only the offline evaluator receives this missing field and its label.
    requested, occurrence = [], {}
    for p, s in literals(parse(action["arguments"])):
        k = occurrence.get(p, 0)
        occurrence[p] = k+1
        if s in last:
            leaf = next((x for x in reversed(p) if x not in {"[]", "*", "@"}), "?")
            detailed = source((action["name"],)+p+(str(k),))
            shared = source(("leaf", leaf, str(k)))
            requested.append(((detailed, shared), s))
    if not requested:
        return None
    return Probe(stream, tuple(dict.fromkeys(requested)), bool(record["reward"]), fold,
                 max(cut-last[v] for _, v in requested))


def records(root, domain, names):
    raw = {}
    users = set()
    for model in ("gpt-4o", "sonnet-35-new"):
        raw[model] = json.loads((Path(root)/f"{model}-{domain}.json").read_text("utf8"))
        users.update(r["info"]["task"]["user_id"] for r in raw[model])
    roster = sorted(users)
    random.Random(20261227).shuffle(roster)
    folds = {u: i % 2 for i, u in enumerate(roster)}
    for model, rows in raw.items():
        for r in rows:
            who = r["info"]["task"]["user_id"]
            yield model, extract(r, folds[who], names)
