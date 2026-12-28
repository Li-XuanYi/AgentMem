"""Separate the current decision from its surviving payload on matched histories.

Offline only. The replacement register is always read by the unmodified
tight-front controller. No intervention is used for benchmark scoring.
"""
from collections import Counter
import json

from .audit import ROOT
from .policy import TOTAL, act, book, rank, unrank, volume
from .run import environment


def intervene(env, e, path):
    """Project into the same wire format or hold the survivor list constant."""
    obs, _ = env.reset(seed=e["seed"])
    state = other = reward = None
    score = 0
    relation = None
    cut = e["swap_step"]-1
    for i in range(104):
        board = tuple(obs.tolist())
        a, next_state, label = act("front", state, board, reward, tight=True)
        if i <= cut:
            b, backup, other_label = act("front", other, board, reward, tight=True, shared=True)
            if i < cut:
                assert a == b
            else:
                assert reward == 0 and [label,other_label] == e["decisions"]
                d,v = e["active"],e["visible"]
                big, small = [book(d, 15*TOTAL//16, old) for old in (False, True)]
                if label == "seam":
                    # At 51 the two registers are identical. The budget
                    # starts to differ only in the outgoing payload.
                    assert state == other and a == b and path == "project"
                    next_state = backup
                else:
                    payload = int.from_bytes(other,"little")-small.states
                    assert payload >= 0
                    projected = (big.states+payload).to_bytes(3,"little")
                    action, wire, chosen = act("front", projected, board, reward, tight=True)
                    assert (action, wire, chosen) == (b, backup, other_label)
                    if path == "project":
                        # Substitute input memory alone. The policy chooses the action.
                        a, next_state = action, wire
                    else:
                        assert path == "matched" and label == "known" and other_label == "probe"
                        # Hold the survivor string fixed at that of the probe.
                        # The location fields must still describe the action actually sent.
                        width = 2*(v+1)
                        half = TOTAL//2
                        keep, address = divmod(int.from_bytes(next_state,"little")-half, width)
                        short = (int.from_bytes(backup,"little")-half)//width
                        assert keep >= 0 and short >= 0
                        active = tuple(k for k in range(13) if board.count(k)<4)
                        normal = book(d, (TOTAL-big.states)//v, False).normal
                        # Are we deleting exactly the oldest item, or also changing
                        # which form is used to carry a promised pair?
                        longer = (int.from_bytes(state,"little")-big.states)//v
                        shorter = payload//v
                        if longer < volume(d, normal):
                            x, = (k for k in active if board.count(k)%2)
                            large = unrank(longer, active)
                            lean = unrank(shorter, active)
                            relation = "one_item" if large == (x,)+lean else "other"
                        else:
                            relation = "pending"
                        letters = tuple(k for k in active if board.count(k)%2 == 0)
                        full, tail = unrank(keep, letters), unrank(short, letters)
                        assert len(full) >= len(tail) and full[len(full)-len(tail):] == tail
                        next_state = (half+rank(tail,letters)*width+address).to_bytes(3,"little")
                        gap = len(full)-len(tail)
            other = backup
        if i == e["step"]-1:
            assert a == e["positions"][int(path=="project")]
        state = next_state
        obs, reward, done, truncated, _ = env.step(a)
        if label == "known" and (i != cut or path != "project"):
            assert reward > 0
        score += reward
        if done or truncated:
            break
    return round(52*score), int(done), i+1, (gap, relation) if path == "matched" else None


def study():
    env, _ = environment()
    data = json.loads((ROOT/"trace.json").read_text(encoding="utf8"))
    entries = []
    cost = Counter()
    for e in data["events"]:
        a, b, c = e["ticks"]
        ticks, done, steps, _ = intervene(env,e,"project")
        assert ticks == c
        cost.update(episodes=1,steps=steps)
        row = dict(seed=e["seed"], actual=a, projected=ticks, projected_complete=done,
                   source=e["decisions"][0])
        if e["decisions"][0] == "known":
            alt, success, length, gap = intervene(env,e,"matched")
            row.update(known_short=alt, known_short_complete=success, removed=gap[0], relation=gap[1])
            cost.update(episodes=1,steps=length)
        entries.append(row)
    env.close()
    return dict(cost=cost, events=entries)


if __name__ == "__main__":
    result = study()
    (ROOT/"projection.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(result["cost"])
