"""Read pinned MERIT traces. The generator and the gold values belong to the evaluator."""

import json
import re
import sys
from contextlib import ExitStack
from unittest.mock import patch
from collections import defaultdict
from pathlib import Path


def read(directory):
    def load(name):
        return [json.loads(line) for line in (directory / name).read_text("utf8").splitlines()]

    logs = load("traces/episodes.jsonl")
    results = load("results.jsonl")
    by_id = {a["episode_id"]: a for a in logs}
    if len(logs) != len(by_id) or set(by_id) != {b["episode_id"] for b in results}:
        raise ValueError("unmatched traces")
    for b in results:
        a = by_id[b["episode_id"]]
        if a["task_id"] != b["task_id"]:
            raise ValueError("task mismatch")
        yield a, b


def messages(a):
    return re.findall(r"(?m)^\[user\] (.*)$", a["transcript"])


def live_calls(a, query):
    # Other prompts may contain old [user] and [tool] lines in the memory.
    _, sep, current = a["transcript"].rpartition("[user] " + query + "\n")
    if not sep:
        raise ValueError("cannot locate live query")
    pre = current.split("\n[user] ")[0]
    names = re.findall(r"(?m)^\[tool ([^\]]+)\]", pre)
    calls = a["tool_calls"][:len(names)]
    if [c["name"] for c in calls] != names:
        raise ValueError("call alignment")
    return calls


def arguments(a, query):
    return [(c["name"], k, str(v)) for c in live_calls(a, query) for k, v in c["args"].items()
            if isinstance(v, (str, int))]


def training(root, domain):
    cases = list(read(root / "runs" / "phaseb" / (domain+"-hard")))
    streams, plans = defaultdict(list), {}
    for a, b in cases:
        if b["condition"] == "C0" and b["seed"] == 0:
            streams[b["arc_id"]].append((b["episode_index"], b["task_id"], messages(a)))
    for i, arc in enumerate(sorted(streams)):
        history = []
        for _, key, texts in sorted(streams[arc]):
            plans[key] = (i, tuple(history), texts[0])
            history.extend(texts)
    for a, b in cases:
        if b["seed"] != 0 or b["condition"] == "C0" or not b["dependent"]:
            continue
        arc_no, history, query = plans[b["task_id"]]
        yield arc_no, (history, query, arguments(a, query)), int(b["success"])


def suite(root, domain, seed):
    # Use the benchmark release, never the recorded model's answer, for scoring.
    sys.path.insert(0, str(Path(root).resolve()))
    try:
        from merit import arcs, d2, d3
    finally:
        sys.path.pop(0)
    generator = {"d1": arcs, "d2": d2, "d3": d3}[domain]
    factory = {"d1": arcs.World, "d2": d2.D2World, "d3": d3.D3World}[domain]
    create = factory.create
    # The pinned suite drops its temporary SQLite worlds without closing them.
    with ExitStack() as cleanup:
        def managed(*args, **kwargs):
            world = create(*args, **kwargs)
            cleanup.callback(world.conn.close)
            return world

        with patch.object(factory, "create", side_effect=managed):
            return generator.generate_suite(base_seed=seed, difficulty="hard")


def holdout(root, domain):
    cases = list(read(root / "runs" / "phasec" / ("mini3-"+domain+"-hard")))
    for seed in (1, 2):
        observed = {b["task_id"]: messages(a) for a, b in cases
                    if b["condition"] == "C0" and b["seed"] == seed}
        for arc in suite(root, domain, seed):
            stream = []
            for e in arc.episodes:
                task = e.task
                texts = observed[task.task_id]
                if texts != list(task.user_messages):
                    raise ValueError("trace and generator disagree")
                for j, text in enumerate(texts):
                    # Unscored second requests may update subsequent decisions.
                    target = str(task.gold_fact_value) if j == 0 and task.dependent else None
                    stream.append((text, target))
            yield stream
