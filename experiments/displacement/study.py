"""Identify response classes by perturbing timing and argument provenance."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations

from .discover import Bank, infer, tokens, shape


def test_set(rows):
    """Minimum distinguishing subset of the late policies."""
    signatures = sorted(set(rows))
    for k in range(len(rows[0])+1):
        for subset in combinations(range(len(rows[0])), k):
            if len({tuple(row[i] for i in subset) for row in signatures}) == len(signatures):
                return list(subset)
    raise AssertionError("no separation")


def table(teacher, tid, current, perturb):
    """Row is an earlier action, column is a later action. Same downstream grader."""
    variants = (None, current, perturb)
    rows = []
    receipts = []
    for x in variants:
        outcomes, schema = [], []
        for y in variants:
            ok, (_, response) = teacher.probe(tid, [x, y])
            outcomes.append(str(int(ok)))
            # Use only field names. No interpretation of success/error strings.
            schema.append(tuple(sorted((response or {}).keys())))
        rows.append("".join(outcomes))
        receipts.append(schema)
    return rows, receipts


def previous(teacher, tid, program):
    arc, i = teacher.primary[tid]
    _, stream = teacher.streams[arc]
    key = tokens(stream[i][0])[program.key]
    found = []
    for n, (text, src) in enumerate(stream[:i]):
        row = tokens(text)
        for sig, pos in program.sources:
            if shape(row) == sig and row[pos] == key:
                found.append((n, src))
    return found


def fit_teacher(teacher):
    examples = list(teacher.examples())
    programs = infer([v for _, v in examples])
    if len(programs) != 1:
        raise ValueError("test harness requires one supported schema per domain")
    program, training = programs[0]
    jobs = [(key, sample) for key, sample in examples
            if shape(tokens(sample[1])) == program.request and sample[2] == program.tool]
    present = {k: (name, params) for k, (_, _, name, params) in examples}
    observed = Counter()
    unchanged = 0
    flags = []
    pairs = set()
    coverage = 0
    for (tid, _), (args, _) in zip(jobs, training, strict=True):
        action = program.call(args)
        other = program.call(args, True)
        rows, receipts = table(teacher, tid, action, other)
        if rows[0] != "010":
            raise ValueError("missing live distinction")
        observed[tuple(rows)] += 1
        flags.append(all(receipts[0][a] != receipts[1][a] == receipts[2][a]
                         for a in (1, 2)))
        pairs.update((receipts[0][j], receipts[1][j]) for j in (1, 2))
        # Isolated action intervention at the last source turn. When the source
        # is the second request, the benchmark has no separate score for it.
        _, source_id = previous(teacher, tid, program)[-1]
        if source_id is not None and source_id in present:
            coverage += 1
            own = present[source_id]
            unchanged += teacher.probe(source_id, [own, action])[0]
    if len(observed) != 1 or len(set(flags)) != 1 or len(pairs) != 1 or not coverage:
        raise ValueError("nonuniform checker or response behavior")
    rows = list(next(iter(observed)))
    subset = test_set(rows)
    # Generate the gate from current-task redundancy and a changed later test.
    gate = (unchanged == coverage and any(rows[1][j] != rows[0][j] for j in subset))
    program.test = [rows, subset, flags[0], gate, next(iter(pairs))]
    return program, dict(examples=len(examples), linked=len(jobs), graded_sources=coverage,
                         preserved=unchanged, queries=teacher.count.copy(),
                         program=asdict(program), code_bytes=len(program.pack())+2)


def diagnostic(teacher, p):
    measurements = Counter()
    by_case = Counter()
    for arc, (seed, stream) in teacher.streams.items():
        if not seed:
            continue
        b, c = Bank(p), Bank(p, rival=True)
        single = Bank(p, global_key=True)
        for text, tid in stream:
            action = b.step(text)
            rival = c.step(text)
            naive = single.step(text)
            if not tid or not teacher.tasks[tid].dependent:
                continue
            measurements["jobs"] += 1
            if action is None or rival is None:
                measurements["missing"] += 1
                continue
            rows, receipts = table(teacher, tid, action, rival)
            by_case["/".join(rows)] += 1
            _, cols, _, gate, _ = p.test
            measurements.update(clean=int(rows[0][1]), rival=int(rows[0][2]),
                                global_hit=int(teacher.probe(tid, [naive])[0]),
                                same_rows=int(rows == p.test[0]),
                                gate=int(gate), null_after=int(rows[1][0]),
                                false_after=int(rows[1][2]),
                                locked_wrong=int(rows[2][1] == "0"),
                                changed=int(any(rows[1][i] != rows[0][i] for i in cols)),
                                receipt_bit=int(all(receipts[0][i] != receipts[1][i] == receipts[2][i]
                                                    for i in (1, 2))))
        measurements["peak"] = max(measurements["peak"], b.peak)
    return dict(total=measurements, tables=by_case)


def islands(teacher, p, budget=512, compact=False):
    """Interleave independent jobs. Charge the explicit local job identifier."""
    by_seed = defaultdict(list)
    for arc, (seed, stream) in teacher.streams.items():
        if seed:
            by_seed[seed].append((arc, stream))
    result = {}
    for count in (1, 2, 5, 10):
        total = Counter()
        for seed, arcs in by_seed.items():
            for start in range(0, len(arcs), count):
                group = arcs[start:start+count]
                b = Bank(p, budget, compact=compact)
                # Namespace messages by a stable local job number, when available.
                longest = max(len(stream) for _, stream in group)
                for i in range(longest):
                    for j, (arc, stream) in enumerate(group):
                        if i >= len(stream):
                            continue
                        text, tid = stream[i]
                        out = b.step(text, job=j)
                        if tid and teacher.tasks[tid].dependent:
                            total["jobs"] += 1
                            if out:
                                total["attempts"] += 1
                                total["success"] += teacher.probe(tid, [out])[0]
                total["peak"] = max(total["peak"], b.peak)
                total["evicted"] += b.evicted
        result[count] = total
    return result


def edits(teacher, p):
    """Synthetic wording controls. No grading or tool calls on changed text."""
    from dataclasses import replace

    out = {}
    for tag, prog in [("shape", replace(p, pattern=[])), ("invariant", p)]:
        summary = Counter()
        for _, (seed, stream) in teacher.streams.items():
            if not seed:
                continue
            banks = {word: Bank(prog) for word in ("now", "never", "today")}
            for text, tid in stream:
                for word, bank in banks.items():
                    eligible = tid and teacher.tasks[tid].dependent
                    variant = text.replace(" now", " "+word) if eligible else text
                    act = bank.step(variant)
                    if eligible:
                        if " now" not in text:
                            raise ValueError("wording control mismatch")
                        summary[word] += int(act is not None)
        out[tag] = summary
    return out


def run(root):
    from . import bound, witness
    from .replay import replay
    from .coupled import audit_worlds
    from .teacher import Teacher

    results = {}
    for domain in ("d1", "d2", "d3"):
        teacher = Teacher(root, domain)
        p, fit = fit_teacher(teacher)
        results[domain] = dict(fit=fit, holdout=diagnostic(teacher, p),
                               wording=edits(teacher, p), interleave=islands(teacher, p),
                               packed=islands(teacher, p, compact=True), replay=replay(teacher, p))
        if domain == "d1":
            results["sqlite"] = [audit_worlds(teacher, p, states=m) for m in (2, 4, 8)]
    results["bound"] = bound.audit()
    results["witness"] = witness.audit()
    return results


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--merit", required=True, type=Path)
    print(json.dumps(run(parser.parse_args().merit), indent=2, sort_keys=True))
