"""Post-freeze evaluator. Ground truth never enters proposal or calibration."""

import json
from collections import Counter, defaultdict
from itertools import combinations

from .data import arguments, holdout, live_calls, messages, read, suite, training
from .paths import Memory, mark, pack, shape, words


def echoes(a, query, program):
    """Which top-level tool outputs repeat the attempted input value?"""
    matched = set()
    for call in live_calls(a, query):
        if call["name"] != program.tool or program.field not in call["args"]:
            continue
        arg = str(call["args"][program.field])
        output = json.loads(call["out"])
        if isinstance(output, dict):
            matched.update(k for k, v in output.items() if str(v) == arg)
    return matched


def learn_echo(root, domain, program):
    """Use phase B arguments and returned values only, without success labels."""
    rows = list(read(root / "runs" / "phaseb" / (domain+"-hard")))
    asks = {b["task_id"]: messages(a)[0] for a, b in rows if b["condition"] == "C0"}
    votes = Counter()
    for a, b in rows:
        if b["condition"] != "C0" and b["dependent"]:
            votes.update(sorted(echoes(a, asks[b["task_id"]], program)))
    if not votes:
        return None
    return votes.most_common(1)[0][0]


def annotate(root, domain, program):
    """After freezing, compare the attempted argument with external truth."""
    variants = list(read(root / "runs" / "phasec" / ("mini3-"+domain+"-hard")))
    counts = Counter()
    groups = defaultdict(list)
    echo = learn_echo(root, domain, program)
    admitted = Counter()
    status = Counter()
    refused = Counter()
    disagree = 0
    conflicts = 0
    for seed in (1, 2):
        probes = {}
        for arc in suite(root, domain, seed):
            history = []
            for e in arc.episodes:
                task = e.task
                if task.dependent:
                    probes[task.task_id] = (tuple(history), task.user_messages[0],
                                            str(task.gold_fact_value))
                history.extend(task.user_messages)
        for a, b in variants:
            if b["seed"] != seed or b["condition"] == "C0" or not b["dependent"]:
                continue
            past, query, gold = probes[b["task_id"]]
            calls = arguments(a, query)
            side = mark(program, past, query, calls)
            if side is None:
                counts["unsupported"] += 1
                continue
            value, = {v for tool, field, v in calls if (tool, field) == (program.tool, program.field)}
            ok = "correct" if value == gold else "wrong"
            outcome = "success" if b["success"] else "failure"
            counts[ok+"_"+outcome] += 1
            if side != int(value == gold):
                raise ValueError("arc has no second-source target")
            accepted = echo is not None and echo in echoes(a, query, program)
            if accepted:
                admitted[ok+"_"+outcome] += 1
            else:
                refused["pre_satisfied" if b["pre_satisfied"] else "other"] += 1
            ok_bit = any(c["name"] == program.tool and json.loads(c["out"]).get("ok") is True
                         for c in live_calls(a, query))
            if ok_bit:
                status[ok+"_"+outcome] += 1
            disagree += int(accepted != ok_bit)
            # Evaluator-only diagnosis after observing the failure mode.
            if value == gold and not b["success"] and b["pre_satisfied"]:
                conflicts += int(any(c["name"] == program.tool
                                     and c["args"].get("order_id") == words(query)[program.key]
                                     and json.loads(c["out"]).get("error") == "order already refunded"
                                     for c in live_calls(a, query)))
            row = ((seed, b["arc_id"]), int(bool(b["success"]) != bool(side)))
            groups[b["condition"]].append(row)
            if accepted:
                groups["echo_"+b["condition"]].append(row)
    triples = {}
    for condition, rows in sorted(groups.items()):
        hist = [0]*4
        for three in combinations(rows, 3):
            if len({arc for arc, _ in three}) == 3:
                hist[sum(e for _, e in three)] += 1
        triples[condition] = hist
    return dict(outcomes=dict(counts), distinct_arc_triples=triples,
                echo_name=echo, admitted=dict(admitted), fixed_ok=dict(status), refused=dict(refused),
                differs_from_ok=disagree, correct_but_already_refunded=conflicts)


def frame(rows):
    """Literal positions that survive within a source across discovery messages."""
    return [v[0] if len(set(v)) == 1 else None for v in zip(*rows, strict=True)]


def align(text, frames):
    """Return a canonical row only when a full anchored window is unique."""
    row = words(text)
    matches = []
    for pattern in frames:
        for i in range(len(row)-len(pattern)+1):
            window = row[i:i+len(pattern)]
            if all(a is None or a == b for a, b in zip(pattern, window)):
                matches.append(" ".join(window))
    return matches[0] if len(matches) == 1 else text


def check(root, domain, program):
    rows = list(training(root, domain))
    past = [words(t) for i, (history, _, _), _ in rows if i < 4 for t in history]
    frames = [frame([row for row in past if shape(row) == source.signature])
              for source in (program.first, program.second)]
    known = {words(query)[program.key] for _, (_, query, _), _ in rows}
    stats = {}
    for edit in ("natural", "wrap", "inside", "rotate"):
        scores = Counter()
        for jobs in holdout(root, domain):
            mem = Memory(program, 1)
            latest = Memory(program, "latest")
            for raw, answer in jobs:
                if shape(words(raw)) == program.second.signature:
                    terms = raw.split()
                    mid = len(terms)//2
                    if edit == "wrap":
                        raw = "Forwarded notice " + raw + " End"
                    if edit == "inside":
                        raw = " ".join(terms[:mid] + ["please"] + terms[mid:])
                    if edit == "rotate":
                        raw = " ".join(terms[mid:] + terms[:mid])
                canonical = align(raw, frames)
                pred = mem.step(canonical)
                other = latest.step(canonical)
                if answer is not None:
                    scores["total"] += 1
                    scores["selected"] += int(pred == answer)
                    scores["latest"] += int(other == answer)
                    if words(raw)[program.key] not in known:
                        scores["unseen_keys"] += 1
                        scores["unseen_correct"] += int(pred == answer)
        stats[edit] = dict(scores)
    return dict(frame_bytes=len(pack(frames)), probes=stats,
                phasec_conditions=annotate(root, domain, program))
