"""A deterministic public rule follower with no generator-side legality feedback."""
from collections import Counter, defaultdict
from dataclasses import replace

from eval_framework.benchmarks.onboarding.kernel.expressions import apply_updates

from .codec import pack, unpack
from .source import (Case, DaySubmission, EventClass, EventKind, MachineEvent, ReportRow,
                     SILENT_DAYS_BEFORE_FOLLOW_UP, Situation, action, delivery,
                     initial_configuration, machine_for)


def follow(case, day, event, costs, timer=False):
    current = case.config
    costs["steps"] += 1
    rules = [r for r in machine_for(case.family).transitions
             if r.from_situation is current.location and r.event_kind is event.kind
             and r.guard.evaluate(current.registers, event)]
    if len(rules) != 1:
        if timer:
            return case, None
        costs["unmatched"] += 1
        regs = replace(current.registers, case_epoch=current.registers.case_epoch + 1)
        return replace(case, config=replace(current, registers=regs), last=day), None
    rule, = rules
    regs = apply_updates(current.registers, event, rule.updates)
    nxt = type(current)(rule.to_situation.evaluate(regs), regs)
    answer = rule.action.evaluate(current, event, nxt) if rule.action else None
    if timer and answer is None:
        return case, None
    return replace(case, config=nxt, last=case.last if timer else day), answer


def advance(case, day, events, costs):
    replies, timer, report = [], None, None
    for event in events:
        if case is not None:
            case, answer = follow(case, day, event, costs)
            if case.config.location == Situation.RESOLVED:
                case = None
        else:
            answer = None
        replies.append(answer)
    if case is not None and day - case.last == SILENT_DAYS_BEFORE_FOLLOW_UP:
        case, timer = follow(case, day, MachineEvent(EventKind.FOLLOW_UP_DUE), costs, True)
    if case is not None:
        report = case.report(day)
    return case, (tuple(replies), timer, report)


def arrivals(world):
    inbox, cutoffs, families = defaultdict(lambda: defaultdict(list)), {}, {}
    for e in world.event_stream:
        if e.event_class in (EventClass.USER, EventClass.EMAIL):
            name, opening, event = delivery(world, e, {})
            if opening:
                families[name] = opening
            inbox[e.day][name].append((e.sequence_no, opening, event))
        elif e.event_class == EventClass.REPORT_CUTOFF:
            cutoffs[e.day] = e.sequence_no
    return inbox, cutoffs, families


def simulate(inbox, cutoffs, mode, decoder=unpack, audit=False):
    # After each call to one_day, packets are the only case data retained for inference.
    packets, submissions, costs = {}, {}, Counter()
    for day, cutoff in cutoffs.items():
        packets, submissions[day] = one_day(day, cutoff, inbox[day], packets, mode, costs, decoder, audit)
        size = 1 + sum(1 + len(name.encode()) + len(p) for name, p in packets.items())
        costs["peak_bytes"] = max(costs["peak_bytes"], size)
        costs["sum_bytes"] += size
    return submissions, costs


def one_day(day, cutoff, incoming, packets, mode, costs, decoder=unpack, audit=False):
    out, rows, actions = {}, [], []
    for name in sorted(packets.keys() | incoming.keys()):
        messages = incoming.get(name, ())
        events = tuple(x[2] for x in messages)
        case = decoder(packets[name], mode) if name in packets else None
        if messages and messages[0][1]:
            family = messages[0][1]
            case = Case(family, day, day, initial_configuration(machine_for(family)))
        case, (answers, timer, report) = advance(case, day, events, costs)
        for (seq, _, _), ans in zip(messages, answers):
            if ans is not None:
                actions.append(action(day, seq, name, ans))
        if timer is not None:
            actions.append(action(day, cutoff, name, timer))
        if case is not None:
            rows.append(ReportRow(day=day, obligation_id=name, **vars(report)))
            out[name] = pack(case, report, mode, events)
            costs["writes"] += 1
            if audit:
                costs["inconsistent"] += int(decoder(out[name], mode).report(day) != report)
    return out, DaySubmission(day, tuple(actions), tuple(rows), report_submitted=True)
