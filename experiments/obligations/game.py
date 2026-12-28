"""Enumerate the finite population and a fixed full-history policy before a cut."""
from itertools import combinations

BOARDS = tuple(combinations(range(16), 2))
ALL = (1 << len(BOARDS)) - 1
SAFE = tuple({a: sum(abs(a//4 - m//4) <= 1 and abs(a%4 - m%4) <= 1 for m in mines)
              for a in range(16) if a not in mines} for mines in BOARDS)


def baseline():
    """Build a history tree, with actions indexed by public responses only."""
    policy, paths = {}, [None] * len(SAFE)

    def build(worlds, actions, h):
        if len(actions) == 14:
            for i in worlds:
                paths[i] = actions, h
            return

        def key(a):
            hist = [0] * 3
            for i in worlds:
                if a in SAFE[i]:
                    hist[SAFE[i][a]] += 1
            return -sum(hist), sum(x*x for x in hist), a

        a = min(set(range(16)) - set(actions), key=key)
        policy[h] = a
        branches = {}
        for i in worlds:
            if a not in SAFE[i]:
                paths[i] = actions + (a,), h
            else:
                branches.setdefault(SAFE[i][a], []).append(i)
        for symbol, subset in branches.items():
            build(subset, actions + (a,), h + (symbol,))
    build(range(len(SAFE)), (), ())
    return policy, paths


def cut(paths, depth):
    """One row per protected world, local indices ordered by board ID."""
    labels, rows, scripts, worlds = {}, [], [], []
    for i, (moves, history) in enumerate(paths):
        if len(history) != 14:
            continue
        h = history[:depth]
        labels[h] = labels.get(h, 0) | (1 << len(rows))
        worlds.append(i)
        rows.append({a: SAFE[i][a] for a in moves[depth:]})
        scripts.append(moves[depth:])
    names = sorted(labels)
    return rows, scripts, worlds, names, [labels[h] for h in names]
