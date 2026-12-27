"""Offline proposal discovery, sealed pilots, held-out extraction, and stress tests."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from .audit import check
from .credit import Ticket, lower, size
from .data import holdout, training
from .many import bound, recover, size_many, stream
from .paths import Memory, mark, pack, propose, shape, words


def archive(rows, n, audit, guard):
    """Writer: no terminal feedback or test answers. The trial schedule is fixed."""
    ticket = Ticket(audit, guard)
    for index, trial, orientation in rows:
        ticket.observe(index, trial, orientation)
    return ticket.seal(n)


def assign(packed, late, n, audit, guard):
    """Reader: the former source choices and all texts are gone."""
    recovered = Ticket.open(n, packed, audit, guard)
    for index, trial, failed in late:
        recovered.observe(index, trial, failed)
    try:
        return recovered.finish(n)
    except ValueError:
        return None, None


def discover(root):
    programs, report, slots = [], [], []
    for domain in ("d1", "d2", "d3"):
        rows = list(training(root, domain))
        initial = [raw for arc, raw, _ in rows if arc < 4]
        program, supports, count = propose(initial)
        programs.append(program)
        bins = defaultdict(list)
        counts = Counter()
        for arc, raw, success in rows:
            if arc < 4:
                continue
            orientation = mark(program, *raw)
            counts[f"{orientation}/{success}"] += 1
            if orientation is not None:
                bins[arc].append((orientation, 1-success))
        report.append(dict(domain=domain, rule=program.record(), votes=supports,
                           candidates=count, discovery_input_bytes=len(pack(initial)),
                           orientation_success=dict(sorted(counts.items()))))
        slots.append(bins)
    return programs, report, slots


def batches(slots):
    # Eligibility depends on the attempted argument only. Order within an arc
    # follows the released results file. Do not move failures to another batch.
    for group in ((4, 5, 6), (7, 8, 9)):
        width = min(len(stream[arc]) for stream in slots for arc in group)
        for k in range(width):
            yield [(i, j, *stream[arc][k]) for i, stream in enumerate(slots, 1)
                   for j, arc in enumerate(group, 1)]


def replay(program, streams, mode, delayed_copy=False, paraphrase=False):
    decisions, peak = [], 0
    for stream in streams:
        mem = Memory(program, mode)
        initial = []
        for text, target in stream:
            signature = shape(words(text))
            if signature == program.first.signature:
                initial.append(text)
            if delayed_copy and signature == program.second.signature:
                mem.step(text)
                # Re-deliver all initial notices, keeping the truth unchanged.
                for old in initial:
                    mem.step(old)
                continue
            if paraphrase and signature == program.second.signature:
                text = "Notice " + text
            pred = mem.step(text)
            if target is not None:
                decisions.append(pred == target)
        peak = max(peak, mem.peak)
    return decisions, peak


def run(root):
    programs, source, slots = discover(root)
    n = len(programs)
    sampled = list(batches(slots))
    trials = []
    for batch in sampled:
        # Incumbent is the second-source program. Mark disagreement with it.
        pre = [(i, j, 1-x) for i, j, x, _ in batch]
        late = [(i, j, f) for i, j, _, f in batch]
        plain = archive(pre, n, False, True)
        full = archive(pre, n, True, True)
        repair, _ = assign(plain, late, n, False, True)
        audited, pilot = assign(full, reversed(late), n, True, True)
        direct = [i for i in range(1, n+1)
                  if sum(1 ^ x ^ f for q, _, x, f in batch if q == i) >= 2]
        trials.append(dict(repair=repair, audit_patch=audited, pilot=pilot, majority=direct))
    # Agreement gate, frozen before held-out evaluation.
    if not trials or len({t["repair"] for t in trials}) != 1 or trials[0]["repair"] is None:
        raise ValueError("inconsistent or empty calibration")
    patch = trials[0]["repair"]
    domains = [list(holdout(root, d)) for d in ("d1", "d2", "d3")]
    metrics = {}
    for profile in ("natural", "duplicate", "prefix"):
        pred = {}
        for mode in ("first", "global", "latest", "accepted"):
            outputs = [replay(p, jobs, (int(i != patch) if mode == "accepted" else mode),
                              profile == "duplicate", profile == "prefix")
                       for i, (p, jobs) in enumerate(zip(programs, domains), 1)]
            pred[mode] = outputs
        metrics[profile] = {
            mode: dict(correct=[sum(v) for v, _ in outputs],
                       total=sum(len(v) for v, _ in outputs),
                       peak_cell_bytes=max(b for _, b in outputs),
                       lost_vs_latest=sum(x and not y for (xs, _), (ys, _) in
                                          zip(pred["latest"], outputs) for x, y in zip(xs, ys)),
                       gained_vs_latest=sum(y and not x for (xs, _), (ys, _) in
                                            zip(pred["latest"], outputs) for x, y in zip(xs, ys)))
            for mode, outputs in pred.items()
        }
    # Counterfactual changes to the *incumbent*, never to the logged outcomes.
    stress = {}
    for d in range(4):
        totals = Counter()
        for broken in combinations(range(1, n+1), d):
            for batch in sampled:
                pre = [(i, j, int(i not in broken) ^ x) for i, j, x, _ in batch]
                late = [(i, j, f) for i, j, _, f in batch]
                majority = tuple(i for i in range(1, n+1) if sum(
                    bit ^ err for (q, _, bit), (_, _, err) in zip(pre, late) if q == i
                ) >= 2)
                proposals = {"majority": majority}
                for audit in (False, True):
                    held = stream(n, pre, audit)
                    final = stream(n, reversed(late), audit, held)
                    proposals["many_audit" if audit else "many"] = recover(n, final, audit)[0]
                for name, guard in (("unguarded", False), ("guarded", True)):
                    message = archive(pre, n, False, guard)
                    candidate, _ = assign(message, late, n, False, guard)
                    proposals[name] = None if candidate is None else ((candidate,) if candidate else ())
                for name, proposed in proposals.items():
                    totals[name+"_batches"] += 1
                    totals[name+"_rejected"] += int(proposed is None)
                    totals[name+"_restored"] += int(proposed == broken)
                    totals[name+"_lost"] += 0
                    totals[name+"_gained"] += 0
                    for candidate in proposed or ():
                        i = candidate-1
                        p, jobs = programs[i], domains[i]
                        current = int(candidate not in broken)
                        before, _ = replay(p, jobs, current)
                        after, _ = replay(p, jobs, 1-current)
                        totals[name+"_lost"] += sum(x and not y for x, y in zip(before, after))
                        totals[name+"_gained"] += sum(y and not x for x, y in zip(before, after))
        stress[d] = dict(totals)
    return dict(discovery=source, pilots=trials, selected=len(trials)*3*n,
                post_review=[check(root, s["domain"], p) for s, p in zip(source, programs)],
                bytes=dict(common_registry=len(pack([p.record() for p in programs])),
                           policy_bytes=(n+7)//8, full_marks=(3*n+7)//8,
                           guarded_repair=len(plain), guarded_audit=len(full)),
                heldout=metrics, injected_incumbent_errors=stress)


def algebra(n):
    table = {}
    for audit, guard in product((False, True), repeat=2):
        name = ("audit" if audit else "repair") + ("_guard" if guard else "")
        table[name] = [size(n, audit, guard), lower(n, audit, guard)]
    for audit in (False, True):
        table["many_audit" if audit else "many"] = [size_many(n, audit), bound(n, audit)]
    return dict(bits_and_lower=table, individual=3*n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merit", type=Path)
    args = parser.parse_args()
    results = {"theory": {n: algebra(n) for n in (3, 15, 63, 255, 1023)}}
    if args.merit:
        results["merit"] = run(args.merit)
    print(json.dumps(results, indent=2, sort_keys=True))
