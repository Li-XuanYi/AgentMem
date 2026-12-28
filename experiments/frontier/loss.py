"""Locate the first loss of the specific address used at a later fork."""
from collections import Counter
import json

from .audit import ROOT
from .policy import TOTAL, act, book, hop, rank, read_new, unrank, volume
from .run import environment


def inspect(state, board, reward, old):
    # Post-hoc decoder only. No labels or address map enter a scoring policy.
    shown = [i for i,c in enumerate(board) if c != 13]
    active = tuple(k for k in range(13) if board.count(k) < 4)
    v, d = len(shown),len(active)
    border = book(d,15*TOTAL//16,old).states if reward == 0 else TOTAL//2
    val = int.from_bytes(state,"little")
    loop = val >= border
    token, pos = divmod(val-border,v) if loop else (val,-1)
    a = shown[pos]
    y = board[a]
    if reward != 0 and loop:
        token //= 2
    letters = active
    form = "ordinary"
    if reward:
        x = y
        if reward < 0:
            x, = (k for k in active if board.count(k)%2 and k != y)
        letters = tuple(i for i in active if i != x)
        form = "second"
    else:
        spec = book(d, (TOTAL-border)//v if loop else border, False)
        if token >= volume(d,spec.normal):
            tail, j = read_new(token, active, y, spec)
            slots = [i for i in range(1,len(tail)+2) if i != j][:len(tail)]
            mapping = {hop(board,a,-1,i):k for i,k in zip(slots, reversed(tail))}
            mapping[hop(board,a,-1,j)] = y
            return mapping, "pending", None
    word = unrank(token, letters)
    locations = [hop(board,a,-1,i+1) for i in range(len(word))]
    mapping = dict(zip(reversed(locations),word))
    # A possibly shorter valid code for the same public cursor.
    short = rank(word[1:],letters)
    if loop:
        if reward != 0:
            short = 2*short+(val-border)//v%2
        short = border+short*v+pos
    return mapping, form, short.to_bytes(3,"little")


def locate(env, e):
    target = e["positions"][0]
    obs, _ = env.reset(seed=e["seed"])
    rich = lean = reward = None
    seen = {}
    loss = first = None
    score = 0
    for i in range(104):
        board = tuple(obs.tolist())
        seen.update((j,x) for j,x in enumerate(board) if x != 13)
        if loss is None and i >= e["last_seen_step"] and board[target] == 13:
            large,kind,cut = inspect(rich,board,reward,False)
            small,_,_ = inspect(lean,board,reward,True)
            assert all(seen[k] == value for m in (large,small) for k,value in m.items())
            assert target in large
            if target not in small and first is None:
                first = i
            if target not in small and kind != "pending" and next(iter(large)) == target:
                check,_,_ = inspect(cut,board,reward,False)
                assert check == {k:v for k,v in large.items() if k != target}
                loss = dict(seed=e["seed"], last=e["last_seen_step"], written_at=first, removal=i,
                            decision=e["step"], form=kind, target=target, gain=e["gain"],
                            lengths=[len(large),len(small)], exact=check==small)
                rich = cut
        a, rich, _ = act("front",rich,board,reward,tight=True)
        if i+1 <= e["step"]:
            b, lean, _ = act("front",lean,board,reward,tight=True,shared=True)
        if i+1 < e["step"]:
            assert a == b
        elif i+1 == e["step"]:
            assert loss and b == e["positions"][1]
            loss["deletion_recreates_fork"] = a == b
        obs, reward, terminal, timeout, _ = env.step(a)
        score += reward
        if terminal or timeout:
            loss.update(steps=i+1,complete=int(terminal),ticks=round(score*52))
            break
    return loss


def study():
    env, _ = environment()
    data = json.loads((ROOT/"trace.json").read_text(encoding="utf8"))
    events = [locate(env,e) for e in data["events"] if e["decisions"][0] == "known"]
    env.close()
    return dict(episodes=len(events),steps=sum(r["steps"] for r in events),events=events)


if __name__ == "__main__":
    result = study()
    print(Counter((e["exact"],e["deletion_recreates_fork"]) for e in result["events"]))
    (ROOT/"loss.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
