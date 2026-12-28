"""Evaluator-only replay of complete MineSweeperEasy action traces."""

from contextlib import closing
from functools import cache
from importlib.metadata import version
from itertools import combinations, count
from math import isclose


_LAYOUTS = tuple(combinations(range(16), 2))


@cache
def _native():
    installed = version("popgym")
    if installed != "1.0.7":
        raise RuntimeError(f"Expected POPGym 1.0.7, found {installed}")
    from popgym.envs import minesweeper

    return minesweeper


def _reset(env, seed):
    obs, _ = env.reset(seed=seed)
    cells = env.get_state().tolist()
    square = _native().HiddenSquare
    if (obs, len(cells), cells.count(square.CLEAR), cells.count(square.MINE)) != (0, 16, 14, 2):
        raise RuntimeError(f"Invalid native reset at seed {seed}")
    return tuple(i for i, value in enumerate(cells) if value == square.MINE)


@cache
def corpus() -> tuple[int, ...]:
    """First native seed for each pair of row-major mine indices, in pair order."""
    first = {}
    with closing(_native().MineSweeperEasy()) as env:
        for seed in count():
            first.setdefault(_reset(env, seed), seed)
            if len(first) == len(_LAYOUTS):
                return tuple(first[layout] for layout in _LAYOUTS)


@cache
def _replay(seed, layout, actions):
    with closing(_native().MineSweeperEasy()) as env:
        if _reset(env, seed) != layout:
            raise ValueError(f"Seed {seed} does not produce layout {layout}")
        opened = set()
        total = 0.0
        for step, cell in enumerate(actions, 1):
            row, col = divmod(cell, 4)
            obs, reward, terminated, truncated, _ = env.step((row, col))
            # POPGym's 3x3 sum includes the center even on a fatal click.
            clue = sum(abs(m // 4 - row) <= 1 and abs(m % 4 - col) <= 1 for m in layout)
            hit = cell in layout
            if hit:
                payoff = -0.5 - 1 / 14
            elif cell in opened:
                payoff = -1 / 24
            else:
                payoff = 1 / 14
                opened.add(cell)
            done = hit or len(opened) == 14
            expected = (clue, payoff, done, step == 14 and not done)
            actual = (obs, reward, terminated, truncated)
            if actual != expected:
                raise RuntimeError(f"Seed {seed}, step {step}: got {actual}, expected {expected}")
            if (terminated or truncated) != (step == len(actions)):
                raise ValueError(f"Trace ends on the wrong step for seed {seed}, step {step}")
            total += reward
        success = env.get_state().tolist().count(_native().HiddenSquare.VIEWED) == 14
        if success != (len(opened) == 14):
            raise RuntimeError(f"Native completion mismatch for seed {seed}")
        return total, success


def verify(seeds, episodes) -> int:
    """Check every (actions, return, success) and count all steps, including cache hits."""
    if len(seeds) != len(_LAYOUTS) or len(episodes) != len(_LAYOUTS):
        raise ValueError("Expected one seed and one episode for each of 120 layouts")
    if any(type(seed) is not int for seed in seeds) or tuple(seeds) != corpus():
        raise ValueError("Expected first reset seeds in layout order")
    steps = 0
    for layout, seed, (actions, reward, success) in zip(_LAYOUTS, seeds, episodes, strict=True):
        if not 1 <= len(actions) <= 14 or any(
            type(a) is not int or not 0 <= a < 16 for a in actions
        ):
            raise ValueError(f"Invalid actions for seed {seed}: {actions!r}")
        native_reward, native_success = _replay(seed, layout, tuple(actions))
        if native_success != success or not isclose(native_reward, reward, abs_tol=1e-12, rel_tol=0):
            raise ValueError(
                f"Seed {seed}: reported {(reward, success)}, native {(native_reward, native_success)}"
            )
        steps += len(actions)
    return steps
