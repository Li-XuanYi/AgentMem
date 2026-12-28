"""Bind only the visible recommendation. No task goals or scoring code."""
from typing import NamedTuple

DOMAINS = ("Attraction","Hotel","Restaurant")
MODES = ("official","spoken","internal","first","sticky","wrong")
EMPTY = bytes(len(DOMAINS))


class Read(NamedTuple):
    domain: str
    field: str
    source: int
    expected: int
    matches: bool
    value_changed: bool


def key(row):
    return int(row["Ref"])+1


def issued(action, tables):
    """Resolve names against actual returns for this turn. Never query again."""
    names = {}
    for intent, domain, slot, value in action:
        if intent == "Recommend" and slot == "Name" and domain in DOMAINS:
            matches = [key(r) for r in tables[domain] if r["name"] == value]
            assert len(matches) == 1
            previous = names.setdefault(domain, matches[0])
            assert previous == matches[0]
    return names


def project(mode, register, proposal, tables, requested, booking, slot_map):
    """A read followed by a response. Only row-dependent fields may change."""
    if mode not in MODES or len(register) != len(DOMAINS):
        raise ValueError("invalid register or mode")
    active = {}
    after = bytearray(register)
    for i, domain in enumerate(DOMAINS):
        if domain not in tables:
            continue
        hit = next((r for r in tables[domain] if key(r) == register[i]), None)
        if hit is None:
            after[i] = 0
        else:
            active[domain] = hit
    out, uses = [], []
    for intent, domain, slot, value in proposal:
        answer = value
        name = booking if domain == "Booking" and intent == "Book" and slot == "Ref" else domain
        rows = tables.get(name, ())
        if name in DOMAINS and rows:
            member = slot_map[name].get(slot,slot)
            if domain == "Booking":
                member = "Ref"
            if intent == "Recommend" and mode in ("first","sticky"):
                selected = active.get(name, rows[0]) if mode == "sticky" else rows[0]
                assert member in selected, (name,slot,member)
                answer = str(selected[member])
            elif (domain == "Booking" or
                  (intent == "Inform" and (domain,slot) in requested and slot != "Choice")):
                # Do not edit a missing field or an ungrounded response.
                if member in rows[0] and str(value) == str(rows[0][member]):
                    row = active.get(name, rows[0])
                    if member in row:
                        answer = str(row[member]) if isinstance(value, str) else row[member]
                        uses.append((name,member,key(row)))
        out.append([intent,domain,slot,answer])
    return out, bytes(after), uses


def write(mode, register, action, tables, *, hidden=None, rng=None, omit=None, clear=False):
    """Only the internal comparator sees unspoken choices."""
    if mode in ("official","first"):
        return EMPTY
    selected = issued(action,tables)
    if mode == "internal":
        selected = hidden
    buf = bytearray(register)
    for domain, index in selected.items():
        if domain == omit:
            if clear:
                buf[DOMAINS.index(domain)] = 0
            continue
        if mode == "wrong":
            others = [key(r) for r in tables[domain] if key(r) != index]
            index = rng.choice(others) if others else 0
        buf[DOMAINS.index(domain)] = index
    return bytes(buf)


def audit(action, tables, references, uses, proposal, booking, requested, slot_map):
    """Measurement only. Compare to a still valid name from a previous turn."""
    by_field = {(d,f):source for d,f,source in uses}
    checked, missing = [], []
    for r, original in zip(action,proposal,strict=True):
        intent,domain,slot,value = r
        name = booking if domain=="Booking" and intent=="Book" and slot=="Ref" else domain
        if name not in references or name not in tables:
            continue
        if domain != "Booking" and not (intent=="Inform" and (name,slot) in requested):
            continue
        member = "Ref" if domain=="Booking" else slot_map[name].get(slot,slot)
        prior = references[name][0]
        expected = next((row for row in tables[name] if key(row)==prior), None)
        if expected is None:
            continue
        source = by_field.get((name,member))
        if source is None or member not in expected:
            # The unmodified actor can emit the literal "unknown" if a
            # restaurant has no phone. Count uncovered fields explicitly.
            reason = ("missing_target" if member not in expected else
                      "unknown" if str(value).lower()=="unknown" else "unattributed")
            missing.append(reason)
            continue
        rows = [r for r in tables[name] if key(r) == source]
        assert len(rows) == 1 and str(rows[0][member]) == str(value)
        checked.append(Read(name,member,source,prior,
                            str(value)==str(expected[member]),value!=original[-1]))
    return checked,missing
