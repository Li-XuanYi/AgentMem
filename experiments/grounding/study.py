"""Task-held-out diagnostic. Evaluate proposals in frozen continuations, never live tools."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import sys

from .learn import Probe, fit, choose, literal
from .sandbox import Sandbox, Score, read
from .stream import facts, scan, size


def patch(plan, changes):
    plan = deepcopy(plan)
    for slot, j in changes:
        x = plan[slot.call][1]
        for key in slot.path[:-1]:
            x = x[key]
        x[slot.path[-1]] = slot.keys[j]
    return plan


def audit(logs, fixture):
    world = Sandbox(fixture / "data", fixture / "tools")
    counts, roles = Counter(), defaultdict(Counter)
    rows, probes, sizes, full_sizes = [], [], [], []
    opportunities, grade_gaps = [], []
    for model, row in read(logs):
        task = row["task_id"]
        tag = (model, task, row["trial"])
        y = Score(world, row)
        old = y.legacy(y.plan)
        counts.update(traces=1, published=y.published, strict=y.strict,
                      missing=int(not y.scored), old=old, text_pass=int(y.text and y.published),
                      text_db_fail=int(y.text and y.published and not y.strict))
        if old != y.published:
            grade_gaps.append(tag)
        slots, peak, peak_full = scan(row["traj"])
        sizes.append(peak)
        full_sizes.append(peak_full)
        rows.append((tag, y, slots))
        counts.update(with_slot=int(bool(slots)), slots=len(slots))
        for s in slots:
            i = s.original
            role = roles[s.role]
            role.update(slots=1, retained=len(s.evidence), original=len(s.full))
            for j in range(len(s.keys)):
                if i == j:
                    continue
                changed = patch(y.plan, [(s, j)])
                reward = y.grade(changed)
                alt_old = int(y.fixed) if y.text else reward
                forward, backward = (facts(s.evidence, a, b) for a, b in [(i, j), (j, i)])
                assert forward == facts(s.full, i, j) and backward == facts(s.full, j, i)
                probes.append(Probe(task, s.role, forward, backward, y.strict, reward,
                                    old, alt_old))
                role.update(probes=1, fixes=int(reward > y.strict), harms=int(reward < y.strict))
                if reward > y.strict:
                    opportunities.append(tag + (s.role, s.turn - s.table_turn))
    counts.update(probes=len(probes), repairable=len(set(a[:3] for a in opportunities)))
    costs = world.count.copy()
    outcomes, moves, programs, storage = defaultdict(Counter), defaultdict(list), {}, {}
    modes = ["strict", "legacy", "direct", "ordinary"] + ["shuffle" + str(i) for i in range(10)]
    for fold in range(5):
        train = [p for p in probes if p.task % 5 != fold]
        rules = {m: fit(train, "shuffle", int(m[7:])) if m.startswith("shuffle")
                 else fit(train, m) for m in modes}
        programs[fold] = rules["strict"]
        storage[fold] = {"rules": {m: size(v) for m, v in rules.items()},
                         "train": size([(p.task, p.role, sorted(p.forward), sorted(p.backward),
                                         p.y, p.alt) for p in train])}
        for tag, y, slots in rows:
            if tag[1] % 5 != fold:
                continue
            cache = {}
            for m in modes + ["disabled", "user", "both", "recent", "full"]:
                def decision(s):
                    if m == "disabled":
                        return s.original
                    if m in ("user", "both"):
                        return literal(s, m == "both")
                    if m in ("recent", "full"):
                        return choose(s, rules["strict"], m)
                    return choose(s, rules[m], budget=int(m != "ordinary"))
                picks = tuple(map(decision, slots))
                if m == "strict":
                    original_read = picks
                if m == "full":
                    assert original_read == picks
                changes = [(s, j) for s, j in zip(slots, picks) if j != s.original]
                if picks not in cache:
                    cache[picks] = y.grade(patch(y.plan, changes)) if changes else y.strict
                result = cache[picks]
                outcomes[m].update(success=result, fixed=int(result > y.strict),
                                   broken=int(result < y.strict), changed_slots=len(changes),
                                   changed_calls=len({s.call for s, _ in changes}),
                                   changed_trials=int(bool(changes)))
                if result != y.strict and m in modes[:4]:
                    moves[m].append(tag + (result - y.strict,))
    return dict(counts=counts, roles=roles, legacy_discrepancies=grade_gaps,
                single_repairs=opportunities, outcomes=outcomes, flips=moves,
                audit_cost=costs, total_cost=world.count, programs=programs, bytes=storage,
                peak={"basis": [median(sizes), max(sizes)],
                      "full": [median(full_sizes), max(full_sizes)]})


if __name__ == "__main__":
    report = audit(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(__file__).with_name("audit.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print(report["counts"], report["outcomes"]["strict"])
