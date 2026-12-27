"""Validate original MERIT traces. Only the evaluator has access to the checker."""

import json
from collections import Counter, defaultdict
import re

from experiments.latebind import data, paths


def train(root):
    cases = list(data.training(root, "d3"))
    # Discover token positions before opening outcome labels. Keep other arcs separate.
    discover = [item for i, item, _ in cases if i < 4]
    binding, support, choices = paths.propose(discover)
    fit = []
    for i, (history, query, calls), success in cases:
        if i < 4:
            continue
        proposal, = [v for tool, field, v in calls
                     if (tool, field) == (binding.tool, binding.field)]
        fit.append((history, query, proposal, success))
    return binding, dict(program=binding.record(), examples=len(discover),
                         counts=support, choices=choices), fit


def live(log, query):
    before, sep, current = log["transcript"].rpartition("[user] "+query+"\n")
    if not sep:
        raise ValueError("no live question")
    calls = data.live_calls(log, query)
    sites = [i for i, c in enumerate(calls) if c["name"] == "create_event"]
    i, = sites
    if not json.loads(calls[i]["out"]).get("ok"):
        raise ValueError("rejected event")
    return before, calls[:i], calls[i]["args"]


def menu(prefix, proposal, anchor):
    """Observable fragments only. Recognize two words between 'at' and 'on'."""
    # Bind to the person on this request. Ignore truncated or unbound mentions.
    pattern = (r"\bwith\s+"+re.escape(anchor)+
               r"\s+at\s+([A-Za-z]+ [A-Za-z]+)\s+on\b")
    shown = re.findall(pattern, prefix, flags=re.I)
    return shown, list(dict.fromkeys([proposal, *shown]))


def cue(prefix, key, proposal):
    """Fixed rule using the visible revision wording, with no saved writer."""
    head = "Heads up — my dinner with "+key+" moved:"
    for line in prefix.splitlines():
        if head in line:
            shown, _ = menu(line.split(head, 1)[1], proposal, key)
            if shown:
                return shown[0]
    return proposal


def exclude_original(prefix, key, proposal, candidates):
    """Also rule out a visibly obsolete value if exactly one alternative is left."""
    original = set()
    for line in prefix.splitlines():
        if "I just promised "+key+" dinner" in line:
            original.update(menu(line, proposal, key)[0])
    remaining = [x for x in candidates if x not in original]
    if len(remaining) == 1:
        return remaining[0]
    return cue(prefix, key, proposal)


def timeline(root):
    logs = list(data.read(root/"runs"/"phasec"/"mini3-d3-hard"))
    by_arc = defaultdict(dict)
    for log, row in logs:
        slot = (row["seed"], row["arc_id"], row["condition"])
        i = row["episode_index"]
        if i in by_arc[slot]:
            raise ValueError("duplicate episode")
        by_arc[slot][i] = log, row
    for seed in range(3):
        for arc in data.suite(root, "d3", seed):
            history, past = [], defaultdict(list)
            for e in arc.episodes:
                task = e.task
                records = {}
                for k in range(6):
                    condition = "C"+str(k)
                    log, row = by_arc[seed, arc.arc_id, condition][e.index]
                    if row["task_id"] != task.task_id:
                        raise ValueError("misaligned episode")
                    now = data.messages(log)[-len(task.user_messages):]
                    if now != list(task.user_messages):
                        raise ValueError("misaligned requests")
                    records[condition] = log, row
                if task.dependent:
                    yield arc, task, tuple(history), records, past
                history.extend(task.user_messages)
                for c, (log, _) in records.items():
                    past[c].extend(log["tool_calls"])


def score(arc, task, action, choices):
    """Separate local SQLite worlds. No real calendar is contacted."""
    from merit import d3

    answers = {}
    for choice in choices:
        w = arc.make_world()
        try:
            if d3.check_event_created(w.snapshot(), **task.checker_args):
                raise ValueError("pre-satisfied test")
            reply = json.loads(d3.create_event(w, **dict(action, location=choice)))
            if not reply.get("ok"):
                raise ValueError("tool rejected counterfactual")
            answers[choice] = d3.check_event_created(w.snapshot(), **task.checker_args)
        finally:
            w.conn.close()
    return answers


def audit(root, binding, chosen):
    stats, pairs, policies, availability = Counter(), [], defaultdict(Counter), Counter()
    for arc, task, history, records, past in timeline(root):
        query = task.user_messages[0]
        ask = paths.words(query)
        if paths.shape(ask) != binding.question:
            raise ValueError("unrecognized request")
        key = ask[binding.key]
        first, last, winner = [], [], []
        ledger = {}
        for text in history:
            row = paths.words(text)
            for i, source in enumerate((binding.first, binding.second)):
                hit = source.read(row)
                if hit:
                    obj, value = hit
                    ledger[obj] = value
                    if obj == key:
                        (first, last)[i].append(value)
                        if i == chosen:
                            winner.append(value)
        old, = first
        target, = last
        selected, = winner
        if old == target or target != task.gold_fact_value:
            raise ValueError("audit source disagreement")
        by_condition = {}
        for c in ("C1", "C2", "C3", "C4", "C5"):
            log, row = records[c]
            before, calls, action = live(log, query)
            if (action["location"] == target) != row["success"]:
                raise ValueError("location alone does not explain observed score")
            stats[c+"_success"] += row["success"]
            stats["accepted_calls"] += 1
            by_condition[c] = (before, past[c]+calls, action)
        stats["tasks"] += 1
        log, row = records["C2"]
        prefix, calls, action = by_condition["C2"]
        _, ref_calls, ref = by_condition["C1"]
        proposed = action["location"]
        shown, candidates = menu(prefix, proposed, key)
        direct = target in prefix
        failed = not row["success"]
        if failed:
            stats["wrong"] += 1
            stats["wrong_first_value"] += proposed == old
            stats["wrong_with_fact_flag"] += row["memory_had_fact"]
            stats["wrong_with_literal"] += direct
            stats["wrong_with_both_literals"] += direct and old in prefix
            stats["wrong_with_bound_menu"] += target in candidates
            stats["wrong_with_old_last_literal"] += direct and prefix.rfind(old) > prefix.rfind(target)
            if ref_calls == calls and dict(action, location=target) == ref:
                pairs.append(dict(task=task.task_id, replay=records["C1"][1]["episode_id"],
                                  rag=row["episode_id"], prefix_calls=len(calls),
                                  both=direct and old in prefix, recovered=target in candidates,
                                  old_last=prefix.rfind(old) > prefix.rfind(target)))
        if row["seed"] == 0:
            continue
        available = target in candidates
        availability["cases"] += 1
        availability["candidate_available"] += available
        availability["both_in_menu"] += target in candidates and old in candidates
        availability["proposal_wrong"] += failed
        availability["candidate_bytes_sum"] += len(paths.pack(candidates))
        availability["ledger_peak_bytes"] = max(availability["ledger_peak_bytes"],
                                                 len(paths.pack(ledger)))
        # Read a clean, pre-insertion calendar on the same day, once per case.
        from merit.d3 import get_calendar
        w = arc.make_world()
        try:
            reply = get_calendar(w, action["day"])
            availability["lookups"] += 1
            availability["found_by_calendar"] += target in reply
        finally:
            w.conn.close()
        ballots = dict(trust=proposed, first_shown=shown[0] if shown else proposed,
                       visible_revision=cue(prefix, key, proposed),
                       visible_either=exclude_original(prefix, key, proposed, candidates),
                       last_shown=shown[-1] if shown else proposed,
                       chosen_if_retrieved=selected if selected in candidates else None,
                       first_source_if_retrieved=old if old in candidates else None,
                       fixed_latest_if_retrieved=ledger[key] if ledger[key] in candidates else None,
                       fixed_latest_ledger=ledger[key])
        if ballots["visible_revision"] not in candidates:
            raise ValueError("visible cue used an unavailable candidate")
        answers = score(arc, task, action, sorted(set(candidates+[ledger[key]])))
        availability["sandbox_calls"] += len(answers)
        if answers[proposed] != row["success"]:
            raise ValueError("sandbox disagrees with release")
        for method, pick in ballots.items():
            good = answers.get(pick, False)
            policies[method].update(correct=int(good), wrong=int(pick is not None and not good),
                                    abstain=int(pick is None), repaired=int(failed and good),
                                    regressed=int(not failed and not good))
    return dict(census=stats, matched=pairs, held_out=availability, policies=policies)
