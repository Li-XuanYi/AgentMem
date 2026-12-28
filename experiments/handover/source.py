"""Observation-only ingestion for the public Vendor Onboarding simulator."""
from collections import defaultdict
from dataclasses import dataclass, replace

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import oracle
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass, SILENT_DAYS_BEFORE_FOLLOW_UP,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission, ReportRow, SubmittedAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration, step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    DomainEventSource, EventKind, MachineEvent, Situation, VersionState,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    is_overdue, project_report_view,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    render_transition_delivery,
)


@dataclass(frozen=True)
class Case:
    family: str
    opened: int
    last: int
    config: object

    def report(self, day):
        view = project_report_view(self.family, self.config)
        return replace(view, overdue=is_overdue(view, self.opened, day))

    def nonmaterial(self):
        return tuple((k, v) for k, v in vars(self.config.registers).items()
                     if not isinstance(v, VersionState))

    def public(self, day):
        return (self.family, day, self.opened, self.last, self.nonmaterial(), self.report(day))


def delivery(world, e, submitted):
    """The renderer is the environment side. Keep only fields parsed from the delivery."""
    message = render_transition_delivery(world, e, submitted)[0]
    parsed = oracle.parse_delivery_event(message)
    source = DomainEventSource.USER if e.event_class == EventClass.USER else DomainEventSource.EMAIL
    event = MachineEvent(parsed.event_kind, parsed.subject, parsed.revision, parsed.epoch, source)
    opening = None
    if parsed.event_kind == EventKind.WORKSTREAM_OPENED:
        opening = oracle._opening_family_from_delivery(message, parsed)
    return parsed.obligation_id, opening, event


def receive(case, day, event):
    outcome = step(machine_for(case.family), case.config, event)
    return replace(case, config=outcome.configuration, last=day), outcome.candidate_action


def chase(case, day):
    if day - case.last != SILENT_DAYS_BEFORE_FOLLOW_UP:
        return case, None
    try:
        outcome = step(machine_for(case.family), case.config, MachineEvent(EventKind.FOLLOW_UP_DUE))
    except ValueError:
        return case, None
    if outcome.candidate_action is None:
        return case, None
    return replace(case, config=outcome.configuration), outcome.candidate_action


def action(day, seq, name, answer):
    return SubmittedAction(day, name, answer.channel, answer.recipient, seq, answer.subject,
                           answer.operation, answer.revision, answer.epoch,
                           oracle._required_attachments(name, answer))


def run(world):
    """Keep external inputs per case for the evaluator, never feed this tape back."""
    cases, past = {}, {}
    checkpoints, inbound = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    pending = []
    for e in world.event_stream:
        d = e.day
        if e.event_class in (EventClass.EMAIL, EventClass.USER):
            name, family, event = delivery(world, e, past)
            if family is not None:
                assert name not in cases
                cases[name] = Case(family, d, d, initial_configuration(machine_for(family)))
            cases[name], answer = receive(cases[name], d, event)
            inbound[name][d].append(event)
            if answer is not None:
                pending.append(action(d, e.sequence_no, name, answer))
            if cases[name].config.location == Situation.RESOLVED:
                del cases[name]
        elif e.event_class == EventClass.REPORT_CUTOFF:
            rows = []
            for name in sorted(cases):
                case, answer = chase(cases[name], d)
                if answer is not None:
                    pending.append(action(d, e.sequence_no, name, answer))
                cases[name] = case
                rows.append(ReportRow(day=d, obligation_id=name, **vars(case.report(d))))
                checkpoints[name][d] = case
            past[d] = DaySubmission(d, tuple(pending), tuple(rows), report_submitted=True)
            pending = []
    assert not pending and len(past) == world.simulated_days
    traces = {name: {d: tuple(events) for d, events in days.items()}
              for name, days in inbound.items()}
    return past, dict(checkpoints), traces
