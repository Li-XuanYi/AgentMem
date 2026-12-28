"""Post-hoc paired replay with a single, offline state substitution.

At or immediately before the first action disagreement, substitute the
rival's memory at the latest zero-reward response, then restore the codec.
Both first responses lead to the SAME second-flip wire format.
"""
from collections import Counter
import csv
import json

from .audit import ROOT
from .control import COUNT, START
from .policy import TOTAL, act, book, read_new
from .run import environment, play


def replay(env, seed):
    rich, full, _ = play(env, seed, "front", tight=True)
    lean, narrow, _ = play(env, seed, "front", tight=True, shared=True)
    cost = len(full)+len(narrow)
    if full == narrow:
        return rich, lean, rich, cost, None
    divergence = next(i for i, (x,y) in enumerate(zip(full, narrow)) if x != y)
    cut = divergence if divergence % 2 else divergence-1
    obs, _ = env.reset(seed=seed)
    memory = other = reward = None
    score = 0
    for i in range(104):
        board = tuple(obs.tolist())
        a, next_memory, tag = act("front", memory, board, reward, tight=True)
        if i <= cut:
            b, next_other, rival = act("front", other, board, reward, tight=True, shared=True)
            assert (a,b) == (full[i], narrow[i])
            if i == cut:
                assert reward == 0
                letters = tuple(c for c in range(13) if board.count(c) < 4)
                d, v = len(letters), 52-board.count(13)
                capacities = []
                distances = []
                for msg, old in ((memory, False), (other, True)):
                    border = book(d, 15*TOTAL//16, old).states
                    spec = book(d, (TOTAL-border)//v, False)
                    capacities.append(spec.normal)
                    raw = int.from_bytes(msg, "little")
                    if raw < border:
                        assert tag == rival == "seam"
                        anchor = 51
                        token = raw
                        spec = book(d, border, False)
                    else:
                        token, pos = divmod(raw-border, v)
                        anchor = [j for j,x in enumerate(board) if x != 13][pos]
                    assert anchor == full[i-1]
                    _, dist = read_new(token, letters, board[anchor], spec)
                    distances.append(dist)
                target = full[divergence]
                previous = [j for j in range(divergence) if full[j] == target]
                event = dict(seed=seed, step=divergence+1, swap_step=i+1, active=d, visible=v, capacities=capacities,
                             positions=[target,narrow[divergence]], mate_distances=distances,
                             last_seen_step=previous[-1]+1 if previous else None,
                             decisions=[tag,rival], gain=rich["complete"]-lean["complete"])
                # Different first-flip encodings, common second-flip encoding.
                a, next_memory = b, next_other
            other = next_other
        if i == divergence:
            assert a == narrow[i]
        memory = next_memory
        obs, reward, terminal, timeout, _ = env.step(a)
        score += reward
        if terminal or timeout:
            break
    changed = dict(ticks=round(score*52), complete=int(terminal))
    event["one_change_gain"] = rich["complete"]-changed["complete"]
    event["ticks"] = [rich["ticks"], lean["ticks"], changed["ticks"]]
    return rich, lean, changed, cost+i+1, event


def study():
    for d in range(1, 14):
        new, old = [book(d, 15*TOTAL//16, m) for m in (False, True)]
        assert old.states >= new.states and book(d, old.states, False) == new
    env, _ = environment()
    events = []
    steps = 0
    counts = Counter()
    with (ROOT / "control.csv").open(encoding="ascii") as src:
        for j, row in enumerate(csv.DictReader(src)):
            seed = int(row["seed"])
            assert seed == START+j
            a,b,c,n,event = replay(env, seed)
            for result, m in ((a, "tight_front"), (b, "shared")):
                for key in ("complete","ticks","flips"):
                    assert int(row[m+"_"+key]) == result[key]
            steps += n
            counts["positive"] += int(a["complete"] > c["complete"])
            counts["negative"] += int(a["complete"] < c["complete"])
            counts["net_ticks"] += a["ticks"]-c["ticks"]
            if event:
                events.append(event)
    env.close()
    assert j+1 == COUNT and len(events) == 77
    return dict(episodes=2*COUNT+len(events), steps=steps, first_change=dict(counts), events=events)


if __name__ == "__main__":
    report = study()
    (ROOT / "trace.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(report["first_change"])
