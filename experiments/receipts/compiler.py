"""Compile one shared read policy for every set of histories allowed to merge.

Small finite, deterministic intervention tables only. No trained model or DB
handle is visible to the deployed writer. A missing branch means abstain.
"""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
import json


@dataclass(frozen=True)
class Trial:
    observed: str
    replies: tuple[str, ...]
    rewards: tuple[int, ...]  # one terminal outcome per tested action mask


@dataclass(frozen=True)
class Rule:
    slot: int  # -1 means no read
    actions: tuple[tuple[str, int], ...]

    def run(self, refs, lookup):
        if self.slot == -1:
            return self.actions[0][1]
        if lookup is None or not 0 <= self.slot < len(refs):
            return None
        reply = lookup(refs[self.slot])
        return dict(self.actions).get(reply)


@dataclass(frozen=True)
class Program:
    encode: dict[str, int]
    rules: tuple[Rule, ...]

    def select(self, history, candidates):
        code = self.encode.get(history)
        return code if code in candidates else None

    def resume(self, code, refs, lookup=None):
        if code is None or not 0 <= code < len(self.rules):
            return None
        return self.rules[code].run(refs, lookup)

    def payload(self):
        return json.dumps([self.encode, [(r.slot, r.actions) for r in self.rules]],
                          sort_keys=True, separators=(",", ":")).encode()


def shared_rule(rows, slots):
    """A decoder must choose its reference before seeing any reply."""
    if not rows:
        raise ValueError("empty evidence")
    for slot in (-1, *slots):
        choices = {}
        for row in rows:
            reply = "" if slot == -1 else row.replies[slot]
            good = {i for i, reward in enumerate(row.rewards) if reward == 1}
            choices[reply] = choices.get(reply, good) & good
            if not choices[reply]:
                break
        else:
            return Rule(slot, tuple(sorted((x, min(a)) for x, a in choices.items())))
    return None


def conflict(rows, slots):
    """Return a minimal cardinality set of visible histories blocking a merge."""
    keys = sorted({r.observed for r in rows})
    for n in range(1, len(keys) + 1):
        for subset in combinations(keys, n):
            if shared_rule([r for r in rows if r.observed in subset], slots) is None:
                return subset
    return ()


def compile_program(rows, slots, cap=None, prefer_reads=False):
    """Minimize codes or total reads over listed calibration rows within a cap."""
    keys = sorted({r.observed for r in rows})
    if not keys or len(keys) > 10:
        raise ValueError("exact search requires 1..10 distinct histories")
    groups = {}
    for mask in range(1, 1 << len(keys)):
        members = [k for i, k in enumerate(keys) if mask & (1 << i)]
        selected = [r for r in rows if r.observed in members]
        rule = shared_rule(selected, slots)
        if rule is not None:
            groups[mask] = (members, rule, len(selected) if rule.slot >= 0 else 0)

    @cache
    def solve(left, room):
        if not left:
            return 0, 0, ()
        if room <= 0:
            return None
        options = []
        first = left & -left
        for mask, (_, _, cost) in groups.items():
            if mask & first and (mask & left) == mask:
                tail = solve(left ^ mask, room - 1)
                if tail is not None:
                    n, reads, blocks = tail
                    options.append((n + 1, reads + cost, (mask,) + blocks))
        key = (lambda v: (v[1], v[0], v[2])) if prefer_reads else None
        return min(options, default=None, key=key)

    result = solve((1 << len(keys)) - 1, len(keys) if cap is None else cap)
    if result is None:
        return None
    blocks = result[2]
    return Program({key: i for i, mask in enumerate(blocks) for key in groups[mask][0]},
                   tuple(groups[m][1] for m in blocks))


def toy_rows(symbols, width, channel="current"):
    """Generate one idealized paired terminal table. Never used during decoding.

    P = pending, D = accepted, R = revoked, U = outcome hidden.
    Each independent order has one previously specified action.
    """
    if channel not in {"current", "missing", "stale"}:
        raise ValueError(channel)
    rows = []
    for observed in product(symbols, repeat=width):
        for world in product(*["PD" if c == "U" else c for c in observed]):
            needed = sum((c == "P") << i for i, c in enumerate(world))
            replies = tuple("accepted" if c == "D" else "open" for c in world)
            if channel == "missing":
                replies = ("unknown",) * width
            if channel == "stale":
                replies = ("open",) * width
            rewards = tuple(int(a == needed) for a in range(1 << width))
            rows.append(Trial("".join(observed), replies, rewards))
    return rows


def demo():
    results = {}
    for symbols, width in (("PD", 2), ("PDR", 2), ("PDRU", 1)):
        for channel in ("current", "missing", "stale"):
            rows = toy_rows(symbols, width, channel)
            program = compile_program(rows, tuple(range(width)))
            results[f"{symbols}-{width}-{channel}"] = (
                len(program.rules) if program else None)
    triangle = [r for r in toy_rows("PD", 2) if r.observed != "DD"]
    results["smallest_conflict"] = conflict(triangle, (0, 1))
    return results


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
