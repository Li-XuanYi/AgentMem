"""Synthesize register programs from first distinguishing donor replays.

Events are (opaque integer opcode, tuple of positive integer handles).
A path carries exactly one handle between consecutive events. Its final
step overwrites a proposed binary read. There are no domain-specific opcodes.
"""

from dataclasses import dataclass
from struct import pack, unpack

from .assays import credit, exposure, replay


@dataclass(frozen=True)
class Case:
    roots: tuple
    events: tuple
    wins: dict  # only for the isolated evaluator, indexed by whole plan


@dataclass(frozen=True)
class Program:
    default: int
    rules: tuple  # (path, write-value), sorted by path then value

    def tables(self):
        # Compile common prefixes to one shared register. Register 0 = root.
        regs, table = {(): 0}, []
        for path, value in self.rules:
            for i, (op, src, dst) in enumerate(path):
                step = path[:i+1]
                if dst >= 0 and step in regs:
                    continue
                target = regs.setdefault(step, len(regs)) if dst >= 0 else 0
                table.append((op, regs[path[:i]], src, target, dst if dst >= 0 else value))
        return len(regs), table

    def binary(self):
        size, table = self.tables()
        return pack("BBB", self.default, size, len(table)) + bytes(
            field for row in table for field in row)

    def execute(self, roots, events, *, wire=False):
        # Only serialized code, registers, proposed reads and fixed roots survive.
        blob = self.binary()
        default, cols, count = blob[:3]
        code = [tuple(blob[i:i+5]) for i in range(3, 3+5*count, 5)]
        regs = [[int(root)]+[0]*(cols-1) for root in roots]
        answer = [default]*len(roots)
        by_op = {}
        for row in code:
            by_op.setdefault(row[0], []).append(row[1:])
        for op, vals in events:
            for i, reg in enumerate(regs):
                pending = {}
                for parent, src, target, arg in by_op.get(op, ()):
                    if src >= len(vals) or not reg[parent] or vals[src] != reg[parent]:
                        continue
                    if target:
                        if arg < len(vals):
                            pending[target] = vals[arg]
                    else:
                        answer[i] = arg
                for j, token in pending.items():
                    reg[j] = token
            if wire:
                fmt = "<" + ("Q"*cols+"B")*len(roots)
                payload = pack(fmt, *(v for i, r in enumerate(regs) for v in (*r, answer[i])))
                row = unpack(fmt, payload)
                regs = [list(row[k:k+cols]) for k in range(0, len(row), cols+1)]
                answer = list(row[cols::cols+1])
        return tuple(answer)


def paths(root, events, depth):
    """Discover token routes in data, retaining only the latest binding per prefix."""
    marks, ends = {(): root}, {}
    for t, (op, vals) in enumerate(events):
        add = {}
        for prev, val in marks.items():
            for src, cell in enumerate(vals):
                if cell != val:
                    continue
                ends[prev+((op, src, -1),)] = t
                if len(prev)+1 < depth:
                    for dst, out in enumerate(vals):
                        if dst != src:
                            add[prev+((op, src, dst),)] = out
        marks.update(add)
    return ends


def consistent(rows, depth, cap):
    return compile_samples([(paths(root, e, depth), y) for root, e, y in rows], cap)


def compile_samples(samples, cap):
    """Exact search over signed writes, charged for shared live registers.

    At the first wrong result, every satisfying extension must add a
    later, correct writer. Branch on these writers only.
    """
    best, best_cost, visits = None, cap+1, 0
    for default in (0, 1):
        seen = set()

        def search(rules):
            nonlocal best, best_cost, visits
            if rules in seen:
                return
            seen.add(rules)
            visits += 1
            prog = Program(default, rules)
            k, table = prog.tables()
            cost = 3 + 5*len(table) + 8*(k-1)
            if cost >= best_cost:
                return
            need = None
            for matches, y in samples:
                last, key, predicted = max(((matches[p], p, b) for p, b in rules
                                            if p in matches), default=(-1, (), default))
                if y == predicted:
                    continue
                used = {p for p, _ in rules}
                valid = [(p, y) for p, t in matches.items()
                         if (t, p) > (last, key) and p not in used]
                if not valid:
                    return
                if need is None or len(valid) < len(need):
                    need = valid
            if need is None:
                best, best_cost = prog, cost
                return
            for rule in sorted(need, key=lambda item: (len(item[0]), item)):
                search(tuple(sorted((*rules, rule))))

        search(())
    return best, visits


def fit(cases, *, max_depth=5, cap=128):
    """Use only whole-plan bits. No case labels, manual status flags or paths."""
    rows, masks, trials = [], [], 0
    for case in cases:
        masks.append(exposure(tuple(case.wins), case.wins))
        trials += len(case.wins)
    steps = []
    # The anchor policy always emits the first binary option for every read.
    for depth in range(1, max_depth+1):
        while True:
            candidate, nodes = consistent(rows, depth, cap)
            steps.append((depth, len(rows), nodes))
            if candidate is None:
                break
            example = None
            for case, tests in zip(cases, masks):
                pred = candidate.execute(case.roots, case.events)
                for i, root in enumerate(case.roots):
                    desired = credit(tests, i, 0)
                    if desired is not None and desired != pred[i]:
                        # Only a failing intervention adds a synthesis constraint.
                        example = (root, case.events, desired)
                        break
                if example is not None:
                    break
            if example is None:
                return candidate, steps, trials
            rows.append(example)
    return None, steps, trials


def score(prog, cases, *, wire=False):
    totals = dict(n=0, strict=0, lost=0, rescued=0, masked=0, exposures=0)
    for case in cases:
        old = (0,)*len(case.roots)
        pred = prog.execute(case.roots, case.events, wire=wire)
        tests = exposure(tuple(case.wins), case.wins)
        harmful = list(replay(old, pred, tests))
        totals["n"] += 1
        totals["strict"] += case.wins[pred]
        totals["lost"] += int(case.wins[old] and not case.wins[pred])
        totals["rescued"] += int(not case.wins[old] and case.wins[pred])
        totals["masked"] += int(not case.wins[old] and not case.wins[pred] and bool(harmful))
        totals["exposures"] += len(harmful)
    return totals
