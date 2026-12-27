"""Synthesize a comparison trajectory, its local observations and online rewrites."""

from collections import deque
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Program:
    choose: tuple  # choose[q][x] selects the reference branch
    emit: tuple    # digit for the new position
    edit: tuple    # map applied uniformly to older digits
    radix: int

    def encode(self, word, start=(0, ())):
        q, cells = start
        for x in word:
            cells = tuple(self.edit[q][x][c] for c in cells) + (self.emit[q][x],)
            q = self.choose[q][x][1]
        return q, cells

    def packed(self, word, start=(0, 0, 0)):
        """A binary program can apply an old-cell update using a single bitset."""
        if self.radix > 2:
            raise ValueError("binary programs only")
        q, bits, n = start
        for x in word:
            remap = self.edit[q][x]
            if remap == (1, 0):
                bits ^= (1 << n) - 1
            elif remap[0] == remap[-1]:
                bits = ((1 << n) - 1) * remap[0]
            bits = 2 * bits + self.emit[q][x]
            q, n = self.choose[q][x][1], n + 1
        return q, bits, n

    def decode(self, m, memory, revisions):
        """Invert the summary without an event log. Propagate sets of possible states."""
        q, cells = memory
        if len(cells) != len(revisions):
            raise ValueError("one revision flag per position")
        # A node consists of the current reference state, the map on all old
        # digits induced by the suffix, and the set of allowed target states
        # at the cut. It suffices to propagate one terminal state at a time.
        possible = {(q, tuple(range(self.radix)), v, v) for v in m.states}
        incoming = [[] for _ in m.states]
        for r in m.states:
            for x in m.letters:
                incoming[self.choose[r][x][1]].append((r, x))
        for digit, bit in zip(reversed(cells), reversed(revisions)):
            before = set()
            for end, tail, after, final in possible:
                for r, x in incoming[end]:
                    if tail[self.emit[r][x]] != digit:
                        continue
                    update = tuple(tail[c] for c in self.edit[r][x])
                    for prev in m.states:
                        if m.move[prev][x][bit] == after:
                            before.add((r, update, prev, final))
            possible = before
        return frozenset(t for r, _, s, t in possible if r == s == 0)


def observers(m, rule, cap):
    """Enumerate closed local colorings up to per-reference renaming."""
    def apply(row, x):
        q, a, b = row
        j = rule[q][x]
        return tuple(m.move[v][x][j] for v in row)

    seen, todo, slots = {0}, [0], [[] for q in m.states]
    while todo:
        q = todo.pop()
        for x in m.letters:
            a, b = m.move[q][x]
            r = (a, b)[rule[q][x]]
            if r not in seen:
                seen.add(r)
                todo.append(r)
            if (a, b) not in slots[r]:
                slots[r].append((a, b))
    pending = [(q, a, b) for q in m.states for a, b in slots[q]]
    rows = set(pending)
    while pending:
        row = pending.pop()
        for x in m.letters:
            r, a, b = t = apply(row, x)
            if t not in rows:
                rows.add(t)
                slots[r].append((a, b))
                pending.append(t)
    rows = sorted(rows)
    choice = tuple(tuple((rule[q][x], m.move[q][x][rule[q][x]])
                         for x in m.letters) for q in m.states)
    edge = {(row, x): apply(row, x) for row in rows for x in m.letters}
    colors = {}

    def generate(i, bound):
        if i == len(rows):
            maps = [[[0] * bound for x in m.letters] for q in m.states]
            for row in rows:
                for x in m.letters:
                    maps[row[0]][x][colors[row]] = colors[edge[row, x]]
            emits = tuple(tuple(colors.get((choice[q][x][1], *m.move[q][x]), 0)
                                for x in m.letters) for q in m.states)
            yield Program(choice, emits, tuple(tuple(map(tuple, group)) for group in maps), bound)
            return
        row = rows[i]
        available = 1 + max((colors[t] for t in rows[:i] if t[0] == row[0]), default=-1)
        for c in range(min(available + 1, bound)):
            colors[row] = c
            assigned = {}
            ok = True
            for t in rows[:i + 1]:
                for x in m.letters:
                    dest = edge[t, x]
                    if dest in colors:
                        key = t[0], colors[t], x
                        if assigned.setdefault(key, colors[dest]) != colors[dest]:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                yield from generate(i + 1, bound)
            del colors[row]

    if cap is None:  # A loss with the entire clamped pair rules out every coarsening.
        for q in m.states:
            for i, pair in enumerate(slots[q]):
                colors[q, *pair] = i
        yield from generate(len(rows), max(map(len, slots)))
    else:
        yield from generate(0, cap)


def witness(m, left, right):
    """Fewest withdrawals exposing a difference, then earliest in lexical order."""
    paths = {(0, 0): (0, ())}
    for x, y in zip(left, right):
        following = {}
        for (p, q), (cost, mask) in paths.items():
            for bit in (0, 1):
                key = m.move[p][x][bit], m.move[q][y][bit]
                choice = cost + 1 - bit, mask + (bit,)
                following[key] = min(following.get(key, choice), choice)
        paths = following
    _, mask, p, q = min((d, bits, p, q) for (p, q), (d, bits) in paths.items() if p != q)
    return mask, m.distinguish(p, q)


class SearchLimit(RuntimeError):
    """Resource limit reached, no certificate either way."""


def check(m, program, exact=True, max_nodes=None):
    """Exhaust all lengths. A pair of cells is followed at the same index."""
    start = 0, 0, frozenset({(0, 0)}), frozenset()
    queue = deque([(start, (), ())])
    visited = {start}
    while queue:
        (p, q, truths, cells), left, right = queue.popleft()
        different = any(a != b for a, b in truths)
        separates = p != q or any(a != b for a, b in cells)
        if (different and not separates) or (exact and separates and not different):
            why = "loss" if different else "excess"
            example = {"kind": why, "left": left, "right": right}
            if different:
                example["test"] = witness(m, left, right)
            return example, len(visited)
        for x, y in product(m.letters, repeat=2):
            outcomes = frozenset((m.move[a][x][j], m.move[b][y][j])
                                 for a, b in truths for j in (0, 1))
            old = {(program.edit[p][x][a], program.edit[q][y][b]) for a, b in cells}
            old.add((program.emit[p][x], program.emit[q][y]))
            dest = (program.choose[p][x][1], program.choose[q][y][1],
                    outcomes, frozenset(old))
            if dest not in visited:
                if max_nodes is not None and len(visited) >= max_nodes:
                    raise SearchLimit(max_nodes)
                visited.add(dest)
                queue.append((dest, left + (x,), right + (y,)))
    return None, len(visited)


def selectors(m, kind):
    # One reference rule shared across all jobs and all lengths.
    if kind in ("actual", "withdraw"):
        yield tuple((int(kind == "actual"),) * len(m.letters) for q in m.states)
        return
    width = len(m.letters) * (len(m.states) if kind == "state" else 1)
    for bits in product((0, 1), repeat=width):
        yield tuple(tuple(bits[q * len(m.letters) + x if kind == "state" else x]
                          for x in m.letters) for q in m.states)


def compile_rule(m, kind="state", cap=2, max_nodes=None):
    """Use loss witnesses to cut selector families and colorings, then certify."""
    refutations, first = [], {}
    counts = dict(selectors=0, uncompressed_losses=0, tables=0, proofs=0)

    def reject(prog, exact):
        for w, v, loss in refutations:
            if (loss or exact) and (prog.encode(w) == prog.encode(v)) == loss:
                return True, None
        counts["proofs"] += 1
        ex, nodes = check(m, prog, exact, max_nodes)
        if ex:
            first.setdefault(ex["kind"], ex)
            refutations.append((ex["left"], ex["right"], ex["kind"] == "loss"))
        return ex is not None, nodes

    for rule in selectors(m, kind):
        counts["selectors"] += 1
        if reject(next(observers(m, rule, None)), False)[0]:
            counts["uncompressed_losses"] += 1
            continue
        for prog in observers(m, rule, cap):
            counts["tables"] += 1
            rejected, nodes = reject(prog, True)
            if not rejected:
                return prog, dict(counts, nodes=nodes, examples=first)
    return None, dict(counts, examples=first)
