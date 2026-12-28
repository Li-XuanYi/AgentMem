"""Generate candidate witnesses only. The audit must replay each native arm."""
from collections import deque

from .graph import B, advance, geometry


def repair(slow, word):
    """Keep the relaxed walk, choosing new interactions and a short ending.

    This is a bounded heuristic, never a source of lower bounds. The map is
    read once. All edits below apply only to private sparse copies of it.
    """
    from .audit import board_at

    board = board_at(slow.unwrapped, False)
    if board is None or not word:
        return
    start, front, move, _ = geometry(board)
    # The low three bits encode the set of matching predicates.
    item, box, opened, closed, wall = 8, 16, 32, 64, 128
    cells = {p: board.hits.get(p, 0) | (
        closed if p in board.closed else opened if p in board.doors else
        box if p in board.boxes else item if p in board.items else 0)
        for p in board.floor}
    walk = ''.join(a for a in word if a in '012')
    crossed = set()
    pose = start
    for a in walk:
        if a == '2':
            crossed.add(front[pose])
        pose = move[pose][int(a)]

    # Keep one shortest F, S and joint witness. F is allowed to end alone.
    best = {}

    def extend(state, action):
        i, f, s, held, edits, path, fast = state
        p = front[i]
        obj = edits.get(p, cells.get(p, wall))
        if action in '012':
            if action == '2' and obj and not obj & opened:
                return
            i = move[i][int(action)]
        elif action == '3' and not held and obj & (item | box):
            held, edits = obj, {**edits, p: 0}
        elif action == '4' and held and not obj:
            edits, held = {**edits, p: held}, 0
        elif action == '5' and obj & (closed | box):
            edits = {**edits, p: 0 if obj & box else obj ^ closed ^ opened}
        else:
            return
        path += action
        q = front[i]
        # Ignore stale verifier hits after pickups. This can miss candidates
        # but native replay, including cache updates, sets all actual costs.
        f, s = advance(f, s, edits.get(q, cells.get(q, wall)) & 7)
        if not f and not fast:
            fast = len(path)
            best[0] = min(best.get(0, (fast, path)), (fast, path))
        if not s:
            for k, cost in ((1, len(path)), (2, fast + len(path))):
                best[k] = min(best.get(k, (cost, path)), (cost, path))
            return
        return i, f, s, held, edits, path, fast

    def run(state, actions):
        for a in actions:
            state = extend(state, a)
            if state is None:
                break
        return state

    states = [(start, board.goals, board.goals | B, 0, {}, '', 0)]
    for a in walk:
        layer = {}
        for state in states:
            i, f, s, held, edits, _, _ = state
            p = front[i]
            obj = edits.get(p, cells.get(p, wall))
            choices = ['']
            if obj & (closed | box) and a == '2':
                choices.append('5')
            if obj & (item | box) and (a == '2' or obj & s):
                choices.append('3')
            if held:
                if a != '2' and not obj and p not in crossed:
                    choices.append('4')
                if obj & (item | box) and (a == '2' or obj & s):
                    # Put the old load aside and immediately clear the way.
                    choices.extend(('0413', '1403', '004003'))
            for prefix in choices:
                nxt = run(state, prefix + a)
                if nxt is None:
                    continue
                # Merge by progress and load to bound the beam. Ignoring
                # old edits here can lose paths, so this is not exhaustive.
                key = nxt[1:4]
                rank = len(nxt[5]) + nxt[6], len(nxt[5]), nxt[5]
                if key not in layer or rank < layer[key][0]:
                    layer[key] = rank, nxt
        states = [nxt for _, nxt in layer.values()]
        if not states:
            break

    # A target carried to B often needs a turn before it can be dropped.
    # Also allow short walks and clearing obstacles when surrounded.
    returns = {}
    for state in states:
        queue = deque([(state, 0)])
        seen = set()
        while queue and len(seen) < 500:
            cur, depth = queue.popleft()
            key = cur[:4] + (frozenset(cur[4].items()),)
            if key in seen:
                continue
            seen.add(key)
            # After B, a second C may still be at its original location.
            # Keep the cheapest starting point for each remaining clause.
            _, f, s, held, _, path, _ = cur
            if not f and s in (2, 4) and not held:
                if s not in returns or len(path) < len(returns[s][5]):
                    returns[s] = cur
            for a in '401235':
                nxt = extend(cur, a)
                if nxt is not None and depth < 5:
                    queue.append((nxt, depth + 1))
    for state in returns.values():
        queue = deque([state])
        seen = set()
        while queue:
            cur = queue.popleft()
            i = cur[0]
            if i in seen:
                continue
            seen.add(i)
            p = front[i]
            obj = cur[4].get(p, cells.get(p, wall))
            for actions in ('0', '1', '52' if obj & (closed | box) else '2'):
                nxt = run(cur, actions)
                if nxt is not None:
                    queue.append(nxt)
    emitted = {word}
    for k in (2, 1, 0):
        if k in best:
            path = best[k][1]
            if path not in emitted and not any(w.startswith(path) for w in emitted):
                emitted.add(path)
                yield path
