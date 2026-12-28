"""Recheck every published suffix with the unmodified simulator, without planning."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import os

from experiments.loops.world import setup, VISIT, parse, physical
from .report import load


def trace(env, seed, word, offset):
    obs, _ = env.reset(seed=seed)
    w = env.unwrapped
    ids = {id(o): j for j, o in enumerate(w.grid.grid) if o}
    seq = []
    for i, a in enumerate(word, 1):
        obs, reward, done, trunc, _ = env.step(int(a))
        assert not done and not trunc and not reward
        if i >= offset:
            seq.append(physical(w, obs['image'], ids))
    return seq


def recheck(pair):
    case, result = pair
    seed = case['seed']
    assert seed == result['seed']
    env = setup(VISIT)
    try:
        with open(os.devnull, 'w') as stream, redirect_stdout(stream):
            bounds = result['bounds']
            times = bounds['J']['times']
            assert sum(times) == bounds['J']['ub']
            prefix = None
            for side, k, stop in zip(('fast', 'slow'), 'FS', times):
                path = case[side]
                new = trace(env, seed, path, case['cut'] - case['gap'])
                if prefix is not None:
                    assert prefix == new
                prefix = new
                assert (parse(env.unwrapped.instrs).b_done == 'success') == (k == 'F')
                assert len(new) == case['gap'] + 1
                line = bounds[k]
                for a, word in line['witnesses'].items():
                    assert a == word[0]
                words = set(line['witnesses'].values()) | {line['word']}
                assert all(len(word) == line['ub'] for word in words)
                assert len(bounds['J']['word']) == times[1]
                words.add(bounds['J']['word'][:stop])
                for word in words:
                    env.reset(seed=seed)
                    tape = path + word
                    for i, a in enumerate(tape, 1):
                        _, reward, done, trunc, _ = env.step(int(a))
                        assert done == (i == len(tape))
                        assert not trunc or done
                        assert (reward > 0) == done
                    assert abs(reward - (1 - .9*len(tape)/result['horizon'])) < 1e-10
    finally:
        env.close()
    return seed


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    with ProcessPoolExecutor(max_workers=int(os.getenv('AGENTMEM_WORKERS', '6'))) as pool:
        for name in ('fresh', 'retro'):
            rows = load(name + '_bounds')
            cases = load(name)['cases']
            assert len(cases) == len(rows)
            seeds = list(pool.map(recheck, zip(cases, rows)))
            assert len(set(seeds)) == len(rows)
            print(name, len(seeds), 'pairs verified')


if __name__ == '__main__':
    main()
