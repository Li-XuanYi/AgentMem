"""Exhaust every distinct ordering of two small decks before native scoring."""
from collections import Counter
import json
from math import factorial
from pathlib import Path

from .policy import MODES, act

ROOT = Path(__file__).parent / "results"


def deals(d, copies):
    counts = [copies]*d

    def visit(prefix):
        if len(prefix) == d*copies:
            yield prefix
        else:
            for i in range(d):
                if counts[i]:
                    counts[i] -= 1
                    yield from visit(prefix+(i,))
                    counts[i] += 1
    yield from visit(())


def simulate(deck, copies, total, mode, events):
    n = len(deck)
    down = n//copies
    memory = reward = None
    permanent = [down]*n
    board = tuple(permanent)
    path = []
    for t in range(2*n):
        a, memory, label = act(mode, memory, board, reward, total=total, copies=copies)
        assert len(memory) == 3 and int.from_bytes(memory, "little") < total
        assert permanent[a] == down
        events[label] += 1
        if t % 2 == 0:
            first = a
            reward = 0
            view = permanent.copy()
        else:
            assert first != a
            reward = 1 if deck[first] == deck[a] else -1
            if label in ("known", "cash"):
                assert reward == 1
            path.append(tuple(sorted((first, a))))
        view[a] = deck[a]
        board = tuple(view)
        if reward > 0:
            permanent = view
            if down not in permanent:
                break
    return path


def exhaustive(d, copies, total):
    events = Counter()
    count = steps = 0
    for deck in deals(d, copies):
        count += 1
        paths = {m:simulate(deck, copies, total, m, events) for m in MODES}
        assert paths["same_new"] == paths["same_old"]
        steps += 2*sum(map(len, paths.values()))
    assert count == factorial(d*copies)//factorial(copies)**d
    return dict(ranks=d, copies=copies, codes=total, deals=count, policies=len(MODES),
                steps=steps, events=dict(events))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    reports = []
    for params in ((4, 2, 128), (3, 4, 256)):
        reports.append(exhaustive(*params))
        print(reports[-1], flush=True)
    (ROOT / "micro.json").write_text(json.dumps(reports, indent=2)+"\n", encoding="utf8")
