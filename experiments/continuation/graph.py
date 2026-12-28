"""Deterministic GoTo progress product. Nothing here is available to a policy."""
from dataclasses import dataclass
from heapq import heappop, heappush

# B occupies the low bit. Other bits are all outstanding C clauses.
B = 1
DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))


def interval(lower, upper):
    """All costs and bounds before the final division are integers."""
    f, s, j = lower
    F, S, J = upper
    assert f <= F and s <= S and j <= J and f <= S
    lo = max(0, j - F - S)
    hi = min(J - f - s, S - f)
    assert 0 <= lo <= hi
    return lo / 2, hi / 2


def advance(f, s, hits):
    # B can unlock C on the same step, including a hit on the very same object.
    return f & ~hits, (s if s & B and not hits & B else s & ~hits)


@dataclass
class Board:
    start: tuple
    floor: set
    closed: set
    items: set
    hits: dict
    goals: int  # mask of C only
    doors: set
    boxes: set


@dataclass
class Search:
    cost: int
    routes: dict  # one witness per optimal first action in the graph
    nodes: int
    refine: set


def geometry(board):
    """Turn and move edges with a unique pose id per oriented cell."""
    cells = [(x, y, a) for x, y in sorted(board.floor) for a in range(4)]
    ids = {p: i for i, p in enumerate(cells)}
    front, move, hits = [], [], []
    for i, (x, y, a) in enumerate(cells):
        dx, dy = DIR[a]
        q = (x+dx, y+dy)
        front.append(q)
        hits.append(board.hits.get(q, 0))
        move.append((ids[x, y, (a-1) % 4], ids[x, y, (a+1) % 4],
                     ids.get((*q, a), i)))
    return ids[board.start], front, move, hits


def shortest(board, geo, which, track, *, relaxed=True, cap=250000):
    """Charge one step per live branch.

    Untracked obstacles are passable. Tracked obstacles need one stationary
    action to clear. A portable target can be picked at its original cell,
    then dropped in a potentially free cell. After that, it can be hit from any pose. Even its
    old location remains usable. The deliberately enlarged graph only needs
    to cover native trajectories, not to approximate each interaction well.
    """
    origin, front, move, hits = geo
    blocks = {p: 1 << i for i, p in enumerate(sorted(track))}
    need = [blocks.get(p, 0) for p in front]
    item = [p in board.items for p in front]
    boxes = [p in board.boxes for p in front]
    space = [p in board.floor and p not in board.doors for p in front]
    # A mobile object matching several leaves can satisfy them all at once.
    # Multiple objects with the same hit mask share one permissive flag.
    masks = sorted({board.hits[p] for p in board.items if p in board.hits})
    bits = {mask: 1 << j for j, mask in enumerate(masks)}
    mobile = [bits.get(h, 0) if it else 0 for h, it in zip(hits, item)]
    available = {flags: tuple(m for m in masks if flags & bits[m])
                 for flags in range(1 << len(masks))}
    f0 = 0 if which == 'S' else board.goals
    s0 = 0 if which == 'F' else board.goals | B
    root = (origin, f0, s0, 0, 0, 0)
    queue, dist = [(0, root)], {root: 0}
    # A bitset collects ALL tied optimal first actions. Positive costs imply
    # that every contributing predecessor is settled before its successor.
    first, parents, ends = {root: 0}, {}, {}
    optimum = None
    count = 0
    while queue:
        cost, key = heappop(queue)
        if cost != dist[key]:
            continue
        if optimum is not None and cost > optimum:
            break
        count += 1
        if count > cap:
            return None
        i, f, s, cleared, hand, dropped = key
        if not (f or s):
            optimum = cost
            for a in range(7):
                if first[key] & (1 << a):
                    ends.setdefault(a, key)
            continue
        cand = cost + bool(f) + bool(s)
        if optimum is not None and cand > optimum:
            continue
        left, right, nxt = move[i]
        options = [(0, left, cleared, hand, dropped),
                   (1, right, cleared, hand, dropped),
                   (6, i, cleared, hand, dropped)]
        blocked = need[i] & ~cleared
        if not blocked and nxt != i and (relaxed or not item[i]):
            options.append((2, nxt, cleared, hand, dropped))
        if blocked and (not item[i] or (relaxed and boxes[i])):
            options.append((5, i, cleared | blocked, hand, dropped))
        # Once B is complete, any still unvisited, unmoved C will be faced
        # before it can be moved. Previously picked objects still matter.
        if relaxed and not hand and item[i] and (
                blocked or ((s & B) and mobile[i] & ~dropped)):
            # -1 reserves the hand for a tracked non-target obstacle.
            options.append((3, i, cleared | need[i], mobile[i] or -1, dropped))
        if relaxed and hand and space[i] and not (item[i] and blocked):
            options.append((4, i, cleared, 0, dropped | max(0, hand)))
        for act, j, opened, pk, dp in options:
            head = first[key] or (1 << act)
            for hit in (hits[j], *available[dp]):
                ff, ss = advance(f, s, hit)
                child = j, ff, ss, opened, pk, dp
                prev = dist.get(child)
                if prev is None or cand < prev:
                    dist[child] = cand
                    first[child] = head
                    parents[child] = [(key, act)]
                    heappush(queue, (cand, child))
                elif cand == prev and head & ~first[child]:
                    first[child] |= head
                    parents[child].append((key, act))
    if optimum is None:
        return None
    routes, refine = {}, set()
    for a, state in ends.items():
        seq = []
        while state != root:
            state, act = next((u, act) for u, act in parents[state]
                              if (first[u] or (1 << act)) & (1 << a))
            if act == 2:
                p = front[state[0]]
                if p in board.closed or p in board.items:
                    refine.add(p)
            seq.append(str(act))
        routes[str(a)] = ''.join(reversed(seq))
    return Search(optimum, routes, count, refine - track)


def refine_search(board, geo, which, relaxed):
    """Tighten only on obstacles actually crossed in a best route."""
    # A drop can't be made onto an occupied B. Track every such cell from
    # the beginning. Other obstacles are refined only if a best path needs them.
    track = {p for p in board.items if board.hits.get(p, 0) & B} if relaxed else set()
    last = None
    total = 0
    for _ in range(7):
        result = shortest(board, geo, which, track, relaxed=relaxed)
        if result is None:
            break
        total += result.nodes
        last = result
        if not result.refine:
            break
        track.update(result.refine)
    if last:
        last.nodes = total
    return last
