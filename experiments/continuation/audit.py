"""Bound permanent erasure and compare it to erasing just one decision."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from experiments.loops.world import VISIT, parse, setup, v
from experiments.loops.optimal import replay
from .graph import Board, geometry, interval, refine_search

OUT = Path(__file__).parent / 'results'
ORDER = ('F', 'S', 'J')


def board_at(w, fast):
    """Only use the relaxation with an exact initial cache and empty hands."""
    root = w.instrs
    first = parse(root)
    after = isinstance(root, v.AfterInstr)
    tail = root.instr_a if after else root.instr_b
    more = isinstance(tail, v.AndInstr)
    leaves = [first.instr_b] + ([tail.instr_a, tail.instr_b] if more else [tail])
    assert not v.use_done_actions and not root.strict
    assert not first.strict and not (more and tail.strict)
    assert first.a_done == 'success' and (first.b_done == 'success') == fast
    assert ((root.b_done if after else root.a_done) == 'success') == fast
    assert (root.a_done if after else root.b_done) != 'success'
    assert not more or 'success' not in (tail.a_done, tail.b_done)
    assert all(isinstance(g, v.GoToInstr) for g in leaves)
    floor, items, closed, hits, positions = set(), set(), set(), {}, {}
    boxes, doors = set(), set()
    for x in range(w.width):
        for y in range(w.height):
            p = x, y
            obj = w.grid.get(x, y)
            if obj and obj.type == 'wall':
                continue
            floor.add(p)
            if obj:
                assert obj.contains is None
                positions[obj] = p
                if obj.type == 'door':
                    doors.add(p)
                    if obj.is_locked:
                        return None
                    if not obj.is_open:
                        closed.add(p)
                else:
                    assert obj.type in ('key', 'box', 'ball')
                    items.add(p)
                    if obj.type == 'box':
                        boxes.add(p)
    if w.carrying is not None:
        return None
    for j, leaf in enumerate(leaves):
        desc = leaf.desc
        if (not desc.obj_set or any(o not in positions for o in desc.obj_set)
                or {positions[o] for o in desc.obj_set} != set(map(tuple, desc.obj_poss))):
            return None
        for obj in desc.obj_set:
            p = positions[obj]
            hits[p] = hits.get(p, 0) | (1 << j)
    if tuple(w.front_pos) in hits:
        return None
    return Board((*map(int, w.agent_pos), int(w.agent_dir)), floor, closed, items,
                 hits, (1 << len(leaves)) - 2, doors, boxes)


def native(start, word):
    """First true terminal on this suffix. Ignore all actions after that."""
    env = deepcopy(start)
    w = env.unwrapped
    for i, a in enumerate(word, 1):
        _, r, done, trunc, _ = env.step(int(a))
        if done or trunc:
            if r > 0:
                assert done and w.step_count <= w.max_steps
                assert abs(r - (1 - .9 * w.step_count / w.max_steps)) < 1e-10
                return i
            break
    return None


def first_set(letters):
    # A stationary relaxed action might project several primitive commands.
    # A charged removal of an empty box could be either pickup or toggle.
    actions = set(letters)
    if '6' in actions:
        actions.update('2345')
    if '3' in actions:
        actions.add('5')
    return actions


def audit(fast, slow, fallback=''):
    a, b = fast.unwrapped, slow.unwrapped
    assert a.step_count == b.step_count and a.max_steps == b.max_steps
    board = board_at(a, True)
    if board is None or board != board_at(b, False):
        return dict(tag='unknown', once='unknown', reason='unsupported initial state')
    geo = geometry(board)
    routes = {}
    bounds = {}
    nodes = 0

    def test(word):
        if word and word not in routes:
            x, y = native(fast, word), native(slow, word)
            assert y is None or (x is not None and x <= y)
            routes[word] = (x, y, x+y if y else None)

    def best(i):
        pairs = [(costs[i], word) for word, costs in routes.items() if costs[i]]
        return min(pairs) if pairs else (None, None)

    for i, name in enumerate(ORDER):
        result = refine_search(board, geo, name, True)
        if result is None:
            return dict(tag='unknown', once='unknown', reason='relaxation limit')
        nodes += result.nodes
        for word in result.routes.values():
            test(word)
        if best(i)[0] != result.cost:
            static = refine_search(board, geo, name, False)
            if static:
                nodes += static.nodes
                for word in static.routes.values():
                    test(word)
        bounds[name] = dict(lb=result.cost, starts=sorted(result.routes))
        bounds[name]['candidates'] = sorted(result.routes.values())
    if any(best(i)[0] != bounds[k]['lb'] for i, k in enumerate(ORDER)):
        from .repair import repair
        # Repair is solely an upper-bound heuristic. No predicted successes
        # or costs are trusted, every suffix is replayed in both environments.
        tried = set()
        for i, k in enumerate(ORDER):
            if best(i)[0] != bounds[k]['lb']:
                for path in bounds[k]['candidates']:
                    if path not in tried:
                        tried.add(path)
                        for candidate in repair(slow, path):
                            test(candidate)
    if not best(2)[0]:
        test(fallback)
    if not best(2)[0]:
        return dict(tag='unknown', once='unknown', reason='no verified common route')
    for i, name in enumerate(ORDER):
        cost, word = best(i)
        line = bounds[name]
        del line['candidates']
        line.update(ub=cost, word=word[:routes[word][min(i, 1)]])
        if name == 'J':
            line.update(times=list(routes[word][:2]))
        else:
            line['witnesses'] = {
                w[0]: w[:cost] for w, t in routes.items() if t[i] == cost}
    low, high = interval(*([bounds[k][side] for k in ORDER] for side in ('lb', 'ub')))
    once = 'unknown'
    F, S, J = [bounds[k] for k in ORDER]
    if high == 0:
        once = 'zero'
    elif F['lb'] == F['ub'] and S['lb'] == S['ub']:
        if F['witnesses'].keys() & S['witnesses'].keys():
            once = 'zero'
        elif first_set(F['starts']).isdisjoint(first_set(S['starts'])):
            once = 'positive'
    tag = 'zero' if high == 0 else 'positive' if low > 0 else 'unknown'
    # A policy failing on either branch can earn at most 1 in total.
    dominates = 2 - .9 * (2*a.step_count + J['ub']) / a.max_steps > 1
    return dict(tag=tag, once=once, lo=low, hi=high, bounds=bounds, nodes=nodes,
                horizon=a.max_steps, native_equivalent=dominates)


def certify(case):
    with open(os.devnull, 'w') as sink, redirect_stdout(sink):
        fast, slow = setup(VISIT), setup(VISIT)
        try:
            _, left, _ = replay(fast, case['seed'], case['fast'])
            _, right, _ = replay(slow, case['seed'], case['slow'])
            assert left == right and len(case['fast']) == len(case['slow']) == case['cut']
            result = audit(fast, slow, case['fallback'])
        finally:
            fast.close()
            slow.close()
    return dict(seed=case['seed'], gap=case['gap'], expert=case['expert'], **result)


def main(names):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with ProcessPoolExecutor(max_workers=int(os.getenv('AGENTMEM_WORKERS', '6'))) as pool:
        for name in names:
            rows = json.loads((OUT / f'{name}.json').read_text(encoding='utf8'))['cases']
            records = []
            for row in pool.map(certify, rows):
                records.append(row)
                print(row['seed'], row['tag'], row['once'], row.get('lo'), row.get('hi'),
                      row.get('nodes'), flush=True)
            (OUT / f'{name}_bounds.json').write_text(
                json.dumps(records, indent=2) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main(sys.argv[1:] or ('retro', 'fresh'))
