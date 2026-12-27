"""Exploratory follow-up after the main table: skip an entire call as a control."""

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

from .invent import Step, Test, discover, run, update
from .learn import Probe, fit, choose
from .sandbox import Sandbox, Score, read
from .study import patch
from .stream import facts, scan


def key(seq, pair):
    # A zero-length observation, invariant to renaming of rows, turns and sources.
    return tuple((c, sign) for c in sorted({e.channel for e in seq})
                 if (sign := run(Test((), c), seq, pair)))


def collisions(pos, neg):
    counts = Counter()
    controls = {m: Counter() for m in ("shortest", "same", "all", "flip")}
    hidden, seen_pos, conditional, transferable = set(), set(), set(), set()
    for bucket, examples in pos.items():
        # Collapse unique words only, never inspect the signs of the held-out pair for fitting.
        programs = {i: set() for i in range(5)}
        # Post-review controls. The table role is constant and erases all evidence.
        fixed = {i: set() for i in range(5)}
        channels = [c for c, _ in bucket[1]]
        words = [Test((Step(c, 1),), d) for c, d in product(channels, repeat=2)]
        for (u, x), (v, y) in product(examples, neg[bucket]):
            if u == v:
                continue
            seen_pos.add((u, x))
            counts["cross_task_pairs"] += 1
            test = discover(x, y, 1)
            if not test:
                counts["unresolved"] += 1
                continue
            counts["separated"] += 1
            hidden.add((u, x))
            same_channel = any(
                run(Test(((ch, role),), ch), *x) != run(Test(((ch, role),), ch), *y)
                for ch, _ in bucket[1] for role in range(2))
            if not same_channel:
                conditional.add((u, x))
                counts["requires_another_channel"] += 1
            rule = test, run(test, *x), run(test, *y)
            fixed_rules = {(w, a, b) for w in words
                           if (a := run(w, *x)) != (b := run(w, *y))}
            for fold in programs:
                if u % 5 != fold and v % 5 != fold:
                    programs[fold].add(rule)
                    fixed[fold].update(fixed_rules)
            assert len(test.script) == 1
            assert run(test, *x) != run(test, *y)
            for seq, pair in (x, y):
                memory = []
                n = max(max(pair) + 1, max((e.mask.bit_length() for e in seq), default=1))
                for e in seq:
                    memory = update(memory, [e], test, n)
                assert run(test, memory, pair) == run(test, seq, pair)
        for (u, x), (v, y) in product(examples, neg[bucket]):
            if u == v or u % 5 != v % 5:
                continue
            counts["held_pairs"] += 1
            tests = programs[u % 5]
            all_rules = fixed[u % 5]
            same = {r for r in all_rules if r[0].script[0].channel == r[0].readout}
            for m, family in (("shortest", tests), ("same", same), ("all", all_rules),
                              ("flip", {(t, b, a) for t, a, b in tests})):
                z = controls[m]
                z["pairs"] += 1
                z["comparisons"] += len(family)
                if not family:
                    z["unavailable"] += 1
                    continue
                signs = set()
                for word, a, b in family:
                    prediction = run(word, *x), run(word, *y)
                    if prediction in ((a, b), (b, a)):
                        signs.add(prediction == (a, b))
                if len(signs) == 1:
                    z["same_direction" if True in signs else "wrong_direction"] += 1
                    if m == "shortest" and True in signs:
                        transferable.add((u, x))
                else:
                    z["abstain"] += 1
    shortest = controls["shortest"]
    counts.update(with_program=shortest["pairs"] - shortest["unavailable"],
                  same_direction=shortest["same_direction"], wrong_direction=shortest["wrong_direction"],
                  abstain=shortest["abstain"])
    counts.update(positive_states=len(seen_pos), separated_positive_states=len(hidden),
                  conditional_positive_states=len(conditional), reused_positive_states=len(transferable))
    counts["controls"] = controls
    return counts


def audit(logs, fixture):
    world = Sandbox(fixture / "data", fixture / "tools")
    controls = defaultdict(Counter)
    pos, neg = defaultdict(list), defaultdict(list)
    groups = defaultdict(set)
    train, silent, rows = [], [], []
    for model, row in read(logs):
        task = row["task_id"]
        tag = (model, task, row["trial"])
        y = Score(world, row)
        slots, _, _ = scan(row["traj"])
        rows.append((tag, y, slots))
        omissions = {}
        for s in slots:
            i = s.original
            if s.call not in omissions:
                omissions[s.call] = y.grade(y.plan[:s.call] + y.plan[s.call+1:])
            skip = omissions[s.call]
            for j in range(len(s.keys)):
                if i == j:
                    continue
                plan = patch(y.plan, [(s, j)])
                alt = y.grade(plan)
                if alt == y.strict:
                    continue
                bit = Probe(task, s.role, facts(s.evidence, i, j),
                            facts(s.evidence, j, i), y.strict, alt, 0, 0)
                if alt:
                    kind = "skip_pass" if skip else "skip_fail"
                    controls[s.role][kind] += 1
                    groups[kind].add(tag)
                    before = world.execute(plan[:s.call])
                    after = world.execute(plan[:s.call+1])
                    controls[s.role]["no_db_change"] += int(before == after)
                    controls[s.role]["pass_without_change"] += int(skip and before == after)
                    if skip:
                        silent.append(bit)
                        continue
                sample = s.evidence, (i, j)
                bucket = s.role, key(*sample)
                (pos if alt else neg)[bucket].append((task, sample))
                train.append(bit)
    results = defaultdict(Counter)
    for fold in range(5):
        part = [p for p in train if p.task % 5 != fold]
        for mode in ("skip", "oriented", "oriented_no_skip"):
            samples = part + [p for p in silent if p.task % 5 != fold] if mode == "oriented_no_skip" else part
            rule = fit(samples, mode)
            for tag, y, slots in rows:
                if tag[1] % 5 != fold:
                    continue
                changes = [(s, j) for s in slots if (j := choose(s, rule)) != s.original]
                result = y.grade(patch(y.plan, changes)) if changes else y.strict
                results[mode].update(success=result, fixed=int(result > y.strict),
                                     broken=int(result < y.strict), changed_trials=int(bool(changes)))
    return dict(by_role=controls, trials={k: len(tags) for k, tags in groups.items()},
                overlap=len(groups["skip_pass"] & groups["skip_fail"]),
                tasks={k: len({t[1] for t in tags}) for k, tags in groups.items()},
                defects=collisions(pos, neg), outcomes=results, cost=world.count)


if __name__ == "__main__":
    report = audit(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(__file__).with_name("null.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print(report)
