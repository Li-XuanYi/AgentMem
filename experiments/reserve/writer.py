"""Each transition recomputes priority solely from the serialized state and new session."""
from bisect import bisect_left
import struct

import numpy as np

from experiments.intervals.writer import HEADER, decode, describe
from .slots import TIERS, cut, layout, packed

# Parameters, count of visible records, rule, tiers, quotas and reserve depth.
FIELDS = struct.Struct("<28fH16sHH")


def serialize(w, mode, tiers, counts, copies, visible, backup, budget):
    if not (len(w) == 28 and len(mode) <= 16 and len(counts) == len(tiers)):
        raise ValueError("bad header")
    head = FIELDS.pack(*w, len(visible), mode.encode(), len(tiers), copies)
    head += struct.pack(f"<{2*len(tiers)}H", *tiers, *counts)
    if len(head) > HEADER:
        raise ValueError("header overflow")
    payload = head.ljust(HEADER, b"\0")+b"".join(t.serialize() for t in visible+backup)
    if len(payload) > budget:
        raise ValueError("byte budget")
    return payload


def unpack(data):
    *w, count, tag, n, copies = FIELDS.unpack_from(data)
    slots = struct.unpack_from(f"<{2*n}H", data, FIELDS.size)
    return (np.array(w), tag.rstrip(b"\0").decode(), slots[:n], slots[n:], copies, count)


def initial(w, budget, mode="slots", copies=1):
    tiers = (160,) if mode == "uniform" else TIERS
    if mode in ("raw", "density"):
        tiers, counts, copies = (), (), 0
    else:
        mix = {"mix": (1,)} if mode == "uniform" else {}
        counts = layout(budget-HEADER, copies, tiers, **mix)
    return serialize(w, mode, tiers, counts, copies, [], [], budget)


def ranked(records, w, mode, tiers):
    sizes = {t.index: t.size for t in records}
    types = {i: bisect_left(tiers, s) for i, s in sizes.items()}
    scores = {t.index: float(describe(t)[0] @ w) for t in records}
    if mode == "density":
        scores = {i: s/sizes[i] for i, s in scores.items()}
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return order, types, sizes


def step(data, batch, budget):
    w, mode, tiers, counts, copies, _ = unpack(data)
    pool = {t.index: t for t in decode(data)}
    for turn in batch:
        if turn.index in pool:
            raise ValueError("duplicate observation")
        pool[turn.index] = turn
    order, types, sizes = ranked(pool.values(), w, mode, tiers)
    if mode in ("raw", "density"):
        win, reserve = packed(order, sizes, budget-HEADER), []
    else:
        win, reserve = cut(order, types, counts, [copies]*len(tiers), mode == "bins")
    return serialize(w, mode, tiers, counts, copies,
                     [pool[i] for i in win], [pool[i] for i in reserve], budget)


def stream(sessions, w, budget, mode="slots", copies=1):
    data = initial(w, budget, mode, copies)
    for batch in sessions:
        data = step(data, batch, budget)
        yield data


def split(data):
    n = unpack(data)[-1]
    rows = list(decode(data))
    return rows[:n], rows[n:]


def recover(data, omitted=None, alternate=None):
    """No old text lookup, priority table, or retained query."""
    w, mode, tiers, counts, _, _ = unpack(data)
    if mode not in ("slots", "bins", "uniform"):
        raise ValueError("no replay guarantee")
    rows = [t for t in decode(data) if t.index != omitted]
    order, types, _ = ranked(rows, w, mode, tiers)
    return cut(order, types, counts if alternate is None else alternate,
               independent=mode == "bins")[0]


def run(sessions, w, budget, mode="slots", copies=1):
    peak = 0
    for data in stream(sessions, w, budget, mode, copies):
        peak = max(peak, len(data))
    visible, backup = split(data)
    _, _, tiers, counts, depth, _ = unpack(data)
    capacity = sum(k*t for k, t in zip(counts, tiers)) if tiers else budget-HEADER
    used = sum(t.size for t in visible)
    return data, dict(peak=peak, final=len(data), visible=used, slots=capacity,
                      unused_visible=capacity-used, records=len(visible),
                      backup=len(backup), backup_bytes=sum(t.size for t in backup),
                      reserved=depth*sum(tiers), quotas=counts)
