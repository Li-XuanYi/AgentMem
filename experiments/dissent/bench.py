"""MemPatch adapter. No hidden metadata is passed to the program."""

from hashlib import sha256
import json
from random import Random
import re

# Order is fixed from the public audit, not learned from the class frequencies.
ACTIONS = ("REVISE", "REJECT_NEW_MEMORY", "RESTRICT_SCOPE", "RESTORE_OR_RELEASE",
           "MARK_UNRESOLVED", "BLOCK", "ESCALATE", "DELETE_OR_FORGET", "NO_WRITE")
SPLITS = ("synthetic", "hard", "real_world")


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def load(root, split, scoring=False):
    if split not in ("calibration", *SPLITS):
        raise ValueError("unknown split")
    path = ("labels/"+split+".labels.jsonl" if scoring else "data/"+split+".jsonl")
    digest = {line.split()[1]: line.split()[0] for line in
              (root/"SHA256SUMS.txt").read_text("utf8").splitlines() if line.strip()}
    raw = (root/path).read_bytes()
    if sha256(raw).hexdigest() != digest[path]:
        raise ValueError(path+" differs from pinned release")
    return [json.loads(line) for line in raw.splitlines()]


def stream(example):
    for event in example["public_input"]["events"]:
        yield frozenset(re.findall("[a-z]+", event["content"].lower()))


def actions(root, seed=33):
    rng = Random(seed)
    return {e["scenario_id"]: rng.randrange(len(ACTIONS)) for e in load(root, "calibration")}


def freeze(path, data):
    body = compact(data)
    if path.exists() and path.read_bytes() != body:
        raise ValueError("different snapshot already exists; use a fresh output directory")
    if not path.exists():
        path.write_bytes(body)
    return sha256(body).hexdigest()


def feedback(root, choices):
    # Scorer. Do not hand the hidden targets back to any training method.
    labels = load(root, "calibration", scoring=True)
    if len(labels) != len(choices) or {r["scenario_id"] for r in labels} != choices.keys():
        raise ValueError("task alignment")
    return {r["scenario_id"]: int(ACTIONS[choices[r["scenario_id"]]] ==
                                   r["expected_memory_operation"]) for r in labels}
