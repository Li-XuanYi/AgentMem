"""Post-hoc one-write intervention in the only failed transfer case of J2."""
import json
from collections import Counter

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import score_run

from .codec import PRIORITIES, candidates, pack, profile, unpack
from .policy import advance, arrivals, one_day
from .runner import MODEL, save
from .witnesses import _json

SEED, NAME, WRITE = 541063, "OBL-00100", 10


def main():
    world = generate_world(SEED, 14)
    inbox, cutoffs, _ = arrivals(world)
    mode = PRIORITIES[json.loads(MODEL.read_text(encoding="utf8"))["permutation_id"]["learned"]]
    packets, prefix, stats = {}, {}, Counter()
    for day in range(1, WRITE + 1):
        if day == WRITE:
            events = tuple(x[2] for x in inbox[day][NAME])
            before, _ = advance(unpack(packets[NAME], mode), day, events, stats)
        packets, prefix[day] = one_day(day, cutoffs[day], inbox[day], packets, mode, stats)
    packet = packets[NAME]
    assert pack(before, before.report(WRITE), mode, events) == packet
    fields = tuple(profile(before, before.report(WRITE)))
    choices = list(candidates(fields))
    runs = []
    for code in [0] + [x[-1] for x in choices]:
        state = {**packets, NAME: packet[:-1] + bytes([code])}
        subs = prefix.copy()
        trace = []
        for day in range(WRITE+1, 15):
            state, subs[day] = one_day(day, cutoffs[day], inbox[day], state, mode, stats)
            sub = subs[day]
            trace.append(dict(day=day, events=[e for _, _, e in inbox[day].get(NAME, ())],
                              action=[a for a in sub.actions if a.obligation_id == NAME],
                              row=next(r for r in sub.report_rows if r.obligation_id == NAME),
                              byte=state[NAME][-1]))
        scores = score_run(world, subs)
        cells = [c for d in scores.daily.values() for c in d.cells if c.obligation_id == NAME]
        runs.append(dict(code=code, original=code == packet[-1], trace=trace,
                         action_errors=[c.day for c in cells if c.due and c.exec_ok < 1],
                         report_errors=[c.day for c in cells if c.report_ok < 1],
                         reasons={c.day: c.reasons for c in cells if c.reasons},
                         stream_score=sum(d.active_day_score for d in scores.daily.values()) / 14))
    save("one_write", _json(dict(seed=SEED, case=NAME, day=WRITE, input=before,
                                 candidates=choices, bytes_per_record=len(packet), runs=runs)))


if __name__ == "__main__":
    main()
