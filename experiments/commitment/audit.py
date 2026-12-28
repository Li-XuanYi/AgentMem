"""Compare action streams with a literal, unpacked implementation of FLEX.md."""

from collections import Counter
from functools import cache
from math import comb, perm

from popgym.envs.concentration import ConcentrationHard
from experiments.commitment.flex import act


@cache
def capacities(width):
    limit = 256 ** width // 52
    limits = {}
    for d in range(1, 14):
        cost = 0
        for length in range(d + 1):
            if cost + perm(d, length) > limit:
                break
            cost += perm(d, length)
            limits[d] = (length, limit - cost)
    for m in range(limits[13][0], 1, -1):
        for d, (_, residual) in limits.items():
            holding = sum(comb(n, 2) * perm(d, n - 1) for n in range(2, m + 1))
            paying = sum((n - 1) * perm(d, n) for n in (m - 1, m) if n >= 2)
            if holding + paying > residual:
                break
        else:
            return limits, m
    raise AssertionError(width)


def extra_fits(items, alphabet, residual):
    # Number of lexicographically earlier words, grouped by first differing slot.
    choices = list(alphabet)
    for i, (_, card) in enumerate(items):
        residual -= choices.index(card) * perm(len(choices) - 1, len(items) - i - 1)
        choices.remove(card)
    return residual > 0


def following(cursor, shown, stats):
    for step in range(1, 53):
        position = (cursor + step) % 52
        if position not in shown:
            if position < cursor:
                stats["wraps"] += 1
            return position
    raise AssertionError("empty board")


def reference(mode, width, stats):
    # Nothing here is reconstructed from the packed state or the implementation's tags.
    limits, m = capacities(width)
    shown = {}  # Permanent positions and their values.
    window = []  # Chronological list of actual (position, value) pairs.
    cursor = -1  # Last position reached by scanning.
    while len(shown) < 52:
        visible = Counter(shown.values())
        available = [v for v in range(13) if visible[v] < 4]
        k, residual = limits[len(available)]
        freq = Counter(value for _, value in window)
        duplicate = next((v for v, count in freq.items() if count == 2), None)
        assert len(window) - len(freq) == int(duplicate is not None)
        assert all(value in available for _, value in window)
        if duplicate is None:
            if len(window) > k:
                window = window[-(k + 1):]
                if mode == "extra" and extra_fits(window, available, residual):
                    stats["extra"] += 1
                else:
                    window = window[-k:]
        else:
            assert mode in ("defer", "always") and len(window) <= m
        # The retained positions must be an exact suffix of the unfinished circular scan.
        scanned = [(cursor - j) % 52 for j in range(52) if (cursor - j) % 52 not in shown]
        assert scanned[:len(window)] == [i for i, _ in reversed(window)]
        if len(window) == len(scanned):
            assert len(window) == 2 and duplicate is not None
            stats["final_pair"] += 1
            (a, ca), (b, cb) = window
            window = []
            first, r1 = yield a, "last pair first", cursor, window
            assert first[a] == ca and r1 == 0
            second, r2 = yield b, "last pair second", cursor, window
            assert second[b] == cb and r2 > 0
            shown.update({a: ca, b: cb})
            continue

        x = following(cursor, shown, stats)
        first, r1 = yield x, "scan", cursor, window
        assert r1 == 0 and first[x] != 13
        cursor = x
        partner = next((item for item in window if item[1] == first[x]), None)
        if partner is not None:
            y, value = partner
            stats["first_hit"] += 1
            if value == duplicate:
                stats["first_hit_oldest"] += 1
            second, r2 = yield y, "first hit", cursor, window
            assert second[x] == second[y] == value and r2 > 0
            window.remove(partner)
            shown.update({x: value, y: value})
            continue

        y = following(x, shown, stats)
        assert y not in {pos for pos, _ in window} and x != y
        second, r2 = yield y, "second scan", cursor, window
        cursor = y
        assert first[x] == second[x] and second[y] != 13
        if second[x] == second[y]:
            assert r2 > 0
            shown.update({x: second[x], y: second[y]})
            continue
        assert r2 < 0
        window.extend([(x, second[x]), (y, second[y])])
        new_pair = any(value == second[y] for _, value in window[:-2])
        if not new_pair and duplicate is None:
            continue
        target = second[y] if new_pair else duplicate
        if duplicate is not None and new_pair:
            reason = "triple" if duplicate == target else "two_pairs"
        elif mode in ("immediate", "extra"):
            reason = "immediate"
        elif len(window) > m:
            reason = "new_exit" if new_pair else "old_exit"
        elif mode == "defer" and visible[target] == 2:
            reason = "spent"
        else:
            stats["retain_new" if new_pair else "retain_old"] += 1
            continue
        stats[reason] += 1
        endpoints = [i for i, value in window if value == target]
        a, b = endpoints[0], endpoints[-1]
        if new_pair:
            assert b == y
        r = len(window) - 1 - window.index((b, target))
        window.remove((a, target))
        window.remove((b, target))
        # The suffix has to fit as soon as the first endpoint is played.
        # Its class still belongs to the alphabet until the second play.
        if mode == "extra" and len(window) > k and not extra_fits(window, available, residual):
            stats["drop_before_pay"] += 1
            window = window[-k:]
        if reason == "old_exit":
            assert len(window) in (m - 1, m) and 2 <= r <= len(window)
            stats[f"old_exit_{len(window)}_{r}"] += 1
        third, r3 = yield a, reason + " first", cursor, window
        assert third[a] == target and r3 == 0
        if reason == "old_exit":
            backwards = [(y - j) % 52 for j in range(1, 52) if third[(y - j) % 52] == 13]
            assert backwards[r - 1] == b
        fourth, r4 = yield b, reason + " second", cursor, window
        assert fourth[a] == fourth[b] == target and r4 > 0
        shown.update({a: target, b: target})


def check(env, mode, width, seed, stats):
    obs, _ = env.reset(seed=seed)
    board = tuple(obs.tolist())
    control = reference(mode, width, stats)
    expected = next(control)
    memory = reward = None
    for turn in range(104):
        action, memory, tag = act(mode, width, memory, board, reward)
        assert isinstance(memory, bytes) and len(memory) == width
        if action != expected[0]:
            raise AssertionError((mode, width, seed, turn, expected, action, tag, board, reward))
        stats["actions"] += 1
        obs, reward, done, truncated, _ = env.step(action)
        board = tuple(obs.tolist())
        if done or truncated:
            assert turn % 2 == 1
            if done:
                assert reward > 0 and 13 not in board
                try:
                    control.send((board, reward))
                except StopIteration:
                    return
                raise AssertionError("environment finished before reference")
            else:
                assert turn == 103
            return
        expected = control.send((board, reward))
    raise AssertionError("missing terminal signal")


if __name__ == "__main__":
    env = ConcentrationHard()
    try:
        for mode in ("defer", "always", "immediate", "extra"):
            for width in (3, 4, 5):
                stats = Counter()
                for seed in range(880000, 880128):
                    check(env, mode, width, seed, stats)
                print(mode, width, dict(stats), flush=True)
    finally:
        env.close()
