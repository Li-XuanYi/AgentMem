"""Bounded daily records. No checkpoint, input history or object identity in the reader."""
from dataclasses import replace
from functools import cache
from itertools import permutations

from .source import Case, Situation, VersionState, initial_configuration, machine_for

FAMILIES = ("supplier_onboarding", "payment_cleanup", "risk_audit")
LOCATIONS = tuple(Situation)
PRIORITIES = tuple(permutations(range(4)))
MISSING, REPLACE, PENDING, APPROVED, STALE = range(5)
STATUS = {"missing": MISSING, "replacement_required": REPLACE,
          "pending_review": PENDING, "verification_stale": STALE}


@cache
def schema(family):
    cfg = initial_configuration(machine_for(family))
    mats, scalars = [], []
    for key, value in vars(cfg.registers).items():
        if isinstance(value, VersionState):
            mats.append(key)
        else:
            scalars.append((key, type(value)))
    assert len(mats) <= 3
    return cfg, tuple(mats), tuple(scalars)


def profile(case, report):
    items = {item.subject: item for item in report.outstanding}
    for name in schema(case.family)[1]:
        state = getattr(case.config.registers, name)
        bounds = (state.required, state.received, state.approved, *state.invalidated)
        if not (1 <= state.required and max(bounds) <= 20 and min(bounds) >= 0
                and 0 not in state.invalidated):
            raise ValueError(bounds)
        if name in items:
            item = items[name]
            yield STATUS[item.condition.value], item.revision, state
        else:
            yield APPROVED, 0, state


def received(r, v, revoked):
    return VersionState(r, v, 0, frozenset([v]) if revoked else frozenset())


def basic(status, shown):
    if status == MISSING:
        return VersionState(shown)
    if status == REPLACE:
        return received(shown, 1, shown == 1)
    if status == PENDING:
        return VersionState(1, shown)
    v = shown if status == STALE else 1
    return VersionState(v, v, v)


def distance(a, b):
    return (abs(a.required - b.required) + abs(a.received - b.received)
            + abs(a.approved - b.approved) + len(a.invalidated ^ b.invalidated))


def six(status, shown, digit):
    if status == REPLACE:
        if digit < 3:
            return received(shown, max(1, shown - 1 - digit), shown == 1)
        return received(shown, (1, shown, min(20, shown + 1))[digit - 3], True)
    if status == PENDING:
        return VersionState(digit + 1, shown)
    if status == APPROVED:
        return VersionState(digit + 1, digit + 1, digit + 1)
    return basic(status, shown)


def digit(status, shown, state):
    if status == REPLACE:
        return min(range(6), key=lambda j: distance(state, six(status, shown, j)))
    if status in (APPROVED, PENDING):
        return min(6, state.required) - 1
    return 0


def candidates(fields):
    # A tuple is (class, material index, self-describing nonzero byte).
    for i, (status, shown, state) in enumerate(fields):
        r, v = state.required, state.received
        offset = 60 * i
        if status == APPROVED and r != 1:
            yield 0, i, offset + r
        if status in (APPROVED, STALE) and v != max(1, shown):
            yield 1, i, offset + 20 + v
        if status == PENDING and r != 1:
            yield 2, i, offset + r
        if status == REPLACE and (v != 1 or (v in state.invalidated) != (r == 1)):
            yield 3, i, offset + 20 + 20 * int(v in state.invalidated) + v


def patch(mat, status, code):
    tag, v = divmod((code - 1) % 60, 20)
    v += 1
    if status in (APPROVED, STALE):
        if tag == 0:
            return VersionState(v, max(v, mat.received), max(v, mat.received))
        return VersionState(mat.required, v, v)
    if status == PENDING:
        return replace(mat, required=v)
    assert status == REPLACE
    return received(mat.required, v, tag == 2)


def choose(fields, mode, names, today):
    if mode == "radix":
        return sum(digit(*f) * 6**i for i, f in enumerate(fields))
    options = sorted(candidates(fields))
    if not options:
        return 0
    if mode == "recent":
        touched = [event.subject.value for event in reversed(today) if event.subject]
        for key in touched:
            for _, i, code in options:
                if names[i] == key:
                    return code
        return options[0][2]
    if mode == "error":
        def gain(opt):
            _, i, code = opt
            status, shown, state = fields[i]
            guess = basic(status, shown)
            return distance(state, guess) - distance(state, patch(guess, status, code))
        return max(options, key=gain)[2]
    return min(options, key=lambda opt: mode.index(opt[0]))[2]


def pack(case, report, mode, today=()):
    _, names, scalars = schema(case.family)
    buf = bytearray([FAMILIES.index(case.family), LOCATIONS.index(case.config.location),
                     case.opened, case.last])
    buf.extend(getattr(case.config.registers, name) for name, _ in scalars)
    fields = tuple(profile(case, report))
    if mode == "full":
        for _, _, state in fields:
            buf.extend([state.required, state.received, state.approved])
            buf.extend(sum(1 << (v - 1) for v in state.invalidated).to_bytes(3, "little"))
    else:
        buf.extend(status * 21 + v for status, v, _ in fields)
        if mode != "base":
            buf.append(choose(fields, mode, names, today))
    return bytes(buf)


def unpack(packet, mode, overrides=None):
    f, loc, opened, last = packet[:4]
    family = FAMILIES[f]
    cfg, names, scalars = schema(family)
    values = {k: cast(packet[4+i]) for i, (k, cast) in enumerate(scalars)}
    raw = packet[4 + len(scalars):]
    if mode == "full":
        assert len(raw) == 6 * len(names)
        for i, key in enumerate(names):
            a = raw[6*i:6*i+6]
            mask = int.from_bytes(a[3:], "little")
            values[key] = VersionState(*a[:3], frozenset(
                j for j in range(1, 21) if mask & (1 << (j-1))))
    else:
        assert len(raw) == len(names) + int(mode != "base")
        patches = overrides if overrides is not None else (() if mode == "base" else (raw[-1],))
        for i, key in enumerate(names):
            status, shown = divmod(raw[i], 21)
            mat = basic(status, shown)
            if mode == "radix":
                mat = six(status, shown, raw[-1] // 6**i % 6)
            else:
                for code in patches:
                    if code and (code - 1) // 60 == i:
                        mat = patch(mat, status, code)
            values[key] = mat
    regs = type(cfg.registers)(**values)
    return Case(family, opened, last, type(cfg)(LOCATIONS[loc], regs))
