"""用标准库和精确分数复核三个运输构造。"""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path


def words(length):
    return product((0, 1), repeat=length)


def compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for tail in compositions(n - first, k - 1):
            yield (first,) + tail


def early_prob(counts, b, h):
    """按 (u,r) 排列的六个动作作用后，b'=1 的概率。"""
    return F(sum(counts[3 * u + r] * (u if r == h else 1 - b)
                 for u, r in product((0, 1), range(3))), sum(counts))


def one_bit_channel(i, prob, w, n, rho):
    """逐步执行真实工具，返回末地址和末位为 1 的概率。"""
    for c in w:
        if i == 0 and c:
            prob = 1 - prob
        prob = rho + (1 - 2 * rho) * prob
        i = (i + 1) % n
    return i, prob


def signed_permutation(f, w):
    for c in w:
        f = (f[-1], (-1 if c else 1) * f[0]) + f[1:-1]
    return f


def check_shift():
    n, den = 4, 12
    feasible, tested = [], 0
    for counts in compositions(den, 6):
        tested += 1
        ok = all(len({early_prob(counts, b, h) for h in range(3)}) == 1
                 for b in (0, 1))
        assert ok == (len(set(counts[:3])) == len(set(counts[3:])) == 1)
        if ok:
            feasible.append(counts)
    assert len(feasible) == 5
    assert all(max(counts) < den for counts in feasible)
    checks = 0
    states = {}
    for counts in feasible:
        p = F(sum(counts[3:]), den)
        beta = (1 - 2 * p) / 3
        intercepts = set()
        for rho, length in product((F(0), F(1, 4)), range(n + 2)):
            for w in words(length):
                signed = signed_permutation((1,) * n, w)
                offset = tuple(beta * (1 - 2 * rho) ** length * s for s in signed)
                if rho == 0 and length == n:
                    intercepts.add(offset)
                for i, b, h in product(range(n), (0, 1), range(3)):
                    j, factual = one_bit_channel(i, F(b), w, n, rho)
                    j2, counter = one_bit_channel(i, early_prob(counts, b, h), w, n, rho)
                    expected = -F(2, 3) * (1 - 2 * factual) + offset[j]
                    assert j == j2 and 1 - 2 * counter == expected
                    checks += 1
        states[str(p)] = len(intercepts)
        assert len(intercepts) == (1 if beta == 0 else 2 ** n)
    return dict(N=n, denominator=den, mixtures_tested=tested,
                feasible_mixtures=len(feasible), pointwise_checks=checks,
                distinct_intercepts_at_length_N_no_bit_noise=states)


def check_blocks():
    n, block, eta = 32, 2, F(1, 2)
    lam = eta ** block
    zero, ones = (0,) * n, (1,) * n
    features = {zero, ones}
    for i, digits in product(range(n), product((-1, 0, 1), repeat=block)):
        f = list(zero)
        for j, v in enumerate(digits):
            f[(i + j) % n] = v
        features.add(tuple(f))
    tested = 0
    for f, w in product(features, words(block)):
        target = signed_permutation(f, w)
        if f == ones:
            minus_mask = tuple(-int(v < 0) for v in target)
            branches = [(lam, ones), (2 * lam, minus_mask), (1 - 3 * lam, zero)]
        else:
            branches = [(lam, target), (1 - lam, zero)]
        assert all(prob >= 0 and g in features for prob, g in branches)
        assert sum(prob for prob, _ in branches) == 1
        for j in range(n):
            assert sum(prob * g[j] for prob, g in branches) == lam * target[j]
        tested += 1
    return dict(N=n, B=block, eta=str(eta), features=len(features),
                tested_feature_block_pairs=tested,
                states_including_buffer=len(features) * (2 ** block - 1),
                full_profile_plus_dead=2 ** n + 1)


def matmul(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)]
            for row in a]


def rotation_check():
    # 复数 x + y ω 用整数对表示，ω² = -1 - ω。相位 (5+8ω)/7。
    def step(x, y):
        return 5 * x - 8 * y, 8 * x - 3 * y

    def twice_real_parts(x, y):
        return (2 * x - y, 2 * y - x, -x - y)

    def make_decoder(x, y, d):
        parts = twice_real_parts(x, y)
        return [[F(3 * d * (i == j) + d + parts[(i + j) % 3], 6 * d)
                 for j in range(3)] for i in range(3)]

    a = [[F(2 ** ((i - j) % 3), 7) for j in range(3)] for i in range(3)]
    horizon = 256
    for seed in ((1, 0), (0, 1), (-1, -1)):
        x, y = seed
        d = 1
        q = make_decoder(x, y, d)
        for _ in range(horizon):
            x, y = step(x, y)
            d *= 7
            q2 = make_decoder(x, y, d)
            assert matmul(a, q) == matmul(q2, a)
            q = q2
    d = 24
    passed, failed, first_failure, profiles = 0, 0, 0, set()
    for p0, p1, p2 in compositions(d, 3):
        x, y = p0 - p2, p1 - p2
        disk = 4 * (x * x + y * y - x * y) <= d * d
        denominator = d
        for l in range(1, horizon + 1):
            x, y = step(x, y)
            denominator *= 7
            if min(twice_real_parts(x, y)) < -denominator:
                assert not disk
                failed += 1
                first_failure = max(first_failure, l)
                break
        else:
            assert disk
            passed += 1
    x, y, d0 = 1, 0, 2
    for _ in range(horizon + 1):
        profiles.add((F(x, d0), F(y, d0)))
        x, y = step(x, y)
        d0 *= 7
    assert len(profiles) == horizon + 1
    # 六个有向折叠动作均为确定性核。A^{-1} 是相应的循环矩阵。
    inv = [[(-1, 2, 0)[(i - j) % 3] for j in range(3)] for i in range(3)]
    assert matmul(a, inv) == [[int(i == j) for j in range(3)] for i in range(3)]
    directed_failures = []
    for i, j in product(range(3), repeat=2):
        if i == j:
            continue
        q = [[int(row == (j if col == i else col)) for col in range(3)] for row in range(3)]
        for length in range(1, horizon + 1):
            q = matmul(a, matmul(q, inv))
            if min(map(min, q)) < 0:
                directed_failures.append(length)
                break
    assert len(directed_failures) == 6
    return dict(horizon=horizon, basis_identities_checked=3 * horizon,
                denominator=d, disk_points=passed, outside_points=failed,
                latest_first_failure=first_failure, distinct_boundary_decoders=len(profiles),
                deterministic_directed_first_failure=directed_failures)


def check_delay():
    eta = F(9999, 10000)
    val = F(1)
    steps = 0
    while val >= F(2, 3):
        val *= eta
        steps += 1
    assert eta ** (steps - 1) >= F(2, 3) > eta ** steps
    return dict(eta=str(eta), last_feasible_length=steps - 1, first_failure=steps)


if __name__ == "__main__":
    report = dict(shift=check_shift(), blocks=check_blocks(),
                  rotation=rotation_check(), delayed_failure=check_delay())
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    Path(__file__).with_suffix(".json").write_text(output, encoding="utf-8")
    print(output, end="")
