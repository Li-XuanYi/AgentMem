"""同权限有限词风险核验。仅使用 Python 标准库，运行后在旁边写 JSON。"""

from collections import Counter
from fractions import Fraction
from functools import cache, reduce
from itertools import permutations, product
from math import gcd, prod
from pathlib import Path
import json


def compose(a, b):
    return tuple(a[i] for i in b)


def quaternion_group():
    # 编码 1,i,j,k,-1,-i,-j,-k 为 0,...,7，以左正则作用表示 Q8。
    def mul(a, b):
        i, j = a % 4, b % 4
        sign = (a // 4) ^ (b // 4)
        if i and j and (i == j or (i, j) in {(2, 1), (3, 2), (1, 3)}):
            sign ^= 1
        return (i ^ j) + 4 * sign

    return tuple(tuple(mul(a, b) for b in range(8)) for a in range(8))


GROUPS = {
    "S3": tuple(permutations(range(3))),
    "D4": tuple(tuple((shift + sign * i) % 4 for i in range(4))
                for sign in (1, -1) for shift in range(4)),
    "Q8": quaternion_group(),
}


def image(g, S):
    return tuple(sorted(g[i] for i in S))


def masks(g, S):
    return sum(1 << g[i] for i in S)


@cache
def subgroups(G):
    e = tuple(range(len(G[0])))
    assert e in G and len(set(G)) == len(G)
    assert all(compose(a, b) in G for a in G for b in G)
    assert any(compose(a, b) != compose(b, a) for a in G for b in G)
    return tuple(H for bits in product((0, 1), repeat=len(G))
                 if e in (H := tuple(a for a, yes in zip(G, bits) if yes))
                 and all(compose(a, b) in H for a in H for b in H))


def check_gauge(G):
    """遍历所有两步固定输入和随机带，核对换元及所有地址。"""
    e = tuple(range(len(G[0])))
    inv = {a: next(b for b in G if compose(a, b) == e) for a in G}
    for a, b in product(G, repeat=2):
        words = set()
        for u, v in product(G, repeat=2):
            x, y = compose(u, a), compose(v, compose(b, inv[u]))
            words.add((x, y))
            assert inv[compose(y, x)] == compose(inv[compose(b, a)], inv[v])
        assert len(words) == len(G)**2
    return len(G)**4


def terminal_reports(G, tables, r):
    """列举一张快照的全部确定性二元报告函数，按整个显示表轨道去重。"""
    k = len(G[0])
    shown = sorted({masks(g, S) for g in G for S in tables})
    all_set = (1 << len(shown)) - 1
    yes_set = [sum(1 << t for t, S in enumerate(shown) if S >> i & 1)
               for i in range(k)]
    rules = {0, all_set}
    for _ in range(r):
        rules = {(left & yes) | (right & (all_set ^ yes))
                 for yes in yes_set for left in rules for right in rules}
    indices = tuple(tuple(shown.index(masks(g, S)) for g in G) for S in tables)
    return {tuple(tuple(rule >> j & 1 for j in idx) for idx in indices) for rule in rules}


def query_rules(G, tables, r):
    return {tuple(x-y for x, y in zip(v0, v1))
            for v0, v1 in terminal_reports(G, tables, r)}


def support_solver(G):
    """二状态、单任务。用正齐次性及平移对称性缩小支持函数的整数递推。"""
    n = len(G)
    left = tuple(tuple(G.index(compose(a, b)) for b in G) for a in G)

    def shifts(d):
        return [tuple(d[j] for j in perm) for perm in left]

    def sign(d):
        return min(d, tuple(-x for x in d))

    @cache
    def normalize(d):
        m = reduce(gcd, d)
        if not m:
            return 0, d
        key = min(sign(v) for v in shifts(tuple(x // m for x in d)))
        return m, key

    @cache
    def children(d):
        groups = Counter(sign(v) for v in shifts(d))
        choices = [tuple(m * x for x in v) for v, m in groups.items()]
        best_scale = {}
        for tail in product((-1, 1), repeat=len(choices) - 1):
            signs = (1,) + tail
            w = tuple(sum(s * x for s, x in zip(signs, column))
                      for column in zip(*choices))
            factor, key = normalize(w)
            best_scale[key] = max(best_scale.get(key, 0), factor)
        return tuple((factor, key) for key, factor in best_scale.items() if factor)

    @cache
    def h(t, d):
        assert sum(d) == 0
        if t == 1:
            return sum(map(abs, d))
        return max((m * h(t - 1, key) for m, key in children(d)), default=0)

    def risks(tables, r, lengths):
        assert any(tuple(image(g, S) for S in tables) == tables[::-1] for g in G)
        directions = {normalize(d) for d in query_rules(G, tables, r)}
        return {t: Fraction(n**t - max(m * h(t, key) for m, key in directions),
                            2 * n**t) for t in lengths}
    return risks


def allocations(rows, M):
    """把每个 (旧状态, 新事件) 的联合计数向量整行分到一个新状态。"""
    zero = (0,) * len(rows[0])
    if M == 2:
        total = tuple(map(sum, zip(*rows)))
        sums = {zero}
        for row in rows:
            sums |= {tuple(a + b for a, b in zip(v, row)) for v in sums}
        for v in sums:
            w = tuple(a - b for a, b in zip(total, v))
            if v <= w:
                yield (v, w) if any(v) else (w,)
        return
    possible = {()}
    for row in rows:
        more = set()
        for channel in possible:
            if len(channel) < M:
                more.add(tuple(sorted(channel + (row,))))
            for j, old in enumerate(channel):
                new = tuple(a + b for a, b in zip(old, row))
                more.add(tuple(sorted(channel[:j] + (new,) + channel[j+1:])))
        possible = more
    yield from possible


def singleton_experiment(G, pair, M, T):
    """T=None 代表子群实验。两假设都是单点表。"""
    k = len(G[0])
    base = tuple(int(i == j) for j in pair for i in range(k))

    def translate(c, a):
        v = [0] * (2*k)
        for i in range(k):
            v[a[i]], v[k+a[i]] = c[i], c[k+i]
        return tuple(v)

    def canonical(rows):
        return tuple(sorted(tuple(sorted(zip(c[:k], c[k:]))) for c in rows))

    if T is None:
        options = set()
        for H in subgroups(G):
            if len(G) // len(H) <= M:
                row = tuple(sum(col) * (len(G) // len(H))
                            for col in zip(*(translate(base, h) for h in H)))
                options.add(canonical((row,)))
        return len(G), tuple(sorted(options))

    channels = {(base,)}
    for t in range(T):
        after = set()
        for z in channels:
            rows = [translate(c, a) for c in z for a in G]
            for out in allocations(rows, M):
                if t + 1 == T:
                    after.add(canonical(out))
                else:
                    # 任意新状态重命名与共同左移不改变下一步所有可达通道。
                    after.add(min(tuple(sorted(translate(c, a) for c in out))
                                  for a in G))
        channels = after
    return len(G)**T, tuple(sorted(channels))


def drop_midpoints(experiment):
    """二状态时，两行之和恒定。只剔除可精确写成另两个可用通道中点的行。"""
    size, options = experiment
    k = len(options[0][0])
    unit = size // k
    base = 2*unit + 1

    def encode(row):
        code = 0
        for x, y in row:
            code = (code * base + x) * base + y
        return code

    full = encode(((unit, unit),)*k)
    points = {encode(p) for rows in options for p in permutations(rows[0])}
    points |= {full - x for x in points}

    def keep(x):
        return not any(2*x-y in points for y in points if y < x)

    return size, tuple(rows for rows in options if keep(encode(rows[0])))


def bayes_risk(experiments, r):
    """整数权重下最大化等先验正确数，允许先开后问和交错回访。"""
    sizes, options = zip(*experiments)
    N = len(sizes)

    def simplify(a, b, opened, t):
        active = []
        for left, pairs in opened:
            pairs = tuple(p for p in pairs if p != (0, 0))
            if not left or len(pairs) <= 1:
                a *= sum(x for x, _ in pairs)
                b *= sum(y for _, y in pairs)
            else:
                active.append((left, pairs))
        scale = gcd(a, b)
        if not scale:
            return 0
        return scale * value(a // scale, b // scale, tuple(sorted(active)), t)

    @cache
    def value(a, b, opened, t):
        if not opened and t == N:
            return max(a, b)
        if not a or not b:
            j = 0 if a else 1
            return max(a, b) * prod(sizes[t:]) * prod(
                sum(p[j] for p in pairs) for _, pairs in opened)
        best = 0
        if t < N:
            best = max(sum(simplify(a, b, opened + ((r, row),), t + 1)
                           for row in channel) for channel in options[t])
        for j, (left, pairs) in enumerate(opened):
            others = opened[:j] + opened[j+1:]
            for i, (x, y) in enumerate(pairs):
                if i and pairs[i-1] == (x, y):
                    continue
                yes = simplify(a*x, b*y, others, t)
                no = simplify(a, b, others + ((left-1, pairs[:i] + pairs[i+1:]),), t)
                best = max(best, yes + no)
        return best

    good = value(1, 1, (), 0)
    value.cache_clear()
    return 1 - Fraction(good, 2 * prod(sizes))


def exact_lp(G, tables, costs, M, T, r):
    """单任务任意两表与不对称错误成本。求二维风险凸包 LP 的原始和对偶证书。"""
    n = len(G)
    if T is None:
        size = n
        channels = { (tuple(n//len(H) if g in H else 0 for g in G),)
                     for H in subgroups(G) if n//len(H) <= M }
    else:
        size = n**T
        initial = tuple(int(g == tuple(range(len(g)))) for g in G)
        channels = {(initial,)}
        shifts = tuple(tuple(G.index(compose(a, g)) for g in G) for a in G)
        for _ in range(T):
            channels = {out for z in channels for out in allocations(
                [tuple(row[i] for i in shift) for row in z for shift in shifts], M)}

    def frontier(points):
        out = []
        for x, y in sorted(set(points)):
            if not out or out[-1][1] > y:
                out.append((x, y))
        return tuple(out)

    rules = terminal_reports(G, tables, r)

    @cache
    def row_losses(c):
        return frontier((costs[0]*sum(w*(1-u) for w, u in zip(c, x)),
                         costs[1]*sum(w*v for w, v in zip(c, y))) for x, y in rules)

    risks = set()
    for channel in channels:
        sums = ((0, 0),)
        for row in channel:
            sums = frontier((x+u, y+v) for x, y in sums for u, v in row_losses(row))
        risks.update(sums)
    points = frontier(risks)
    # 二维中的最优点可以由一个顶点或一条线段与对角线的交点实现。
    candidates = [(Fraction(max(x, y)), i, i, Fraction(1))
                  for i, (x, y) in enumerate(points)]
    for i, (x, y) in enumerate(points):
        for j, (u, v) in enumerate(points):
            if x < y and u > v:
                p = Fraction(u-v, u-v+y-x)
                candidates.append((p*x+(1-p)*u, i, j, p))
    value, i, j, p = min(candidates)
    # 找到先验 q 使每个确定程序的加权风险都不小于原始最优值。
    q = max([Fraction(0)] + [(value-y)/(x-y) for x, y in points if x > y])
    assert 0 <= q <= 1 and min(q*x+(1-q)*y for x, y in points) == value
    denom = size * max(costs)
    return dict(risk=str(value/denom), prior0=str(q), left_weight=str(p),
                vertices=[[str(Fraction(v, denom)) for v in points[l]] for l in (i, j)],
                terminal_channels=len(channels), pareto_points=len(points))


def main():
    data = {"gauge_checks": {}, "support": [], "finite": [], "lp": []}
    reference = {}
    checks = 0
    for name, G in GROUPS.items():
        Hs = subgroups(G)
        data["gauge_checks"][name] = {
            "order": len(G), "subgroups_by_index": dict(sorted(Counter(
                len(G) // len(H) for H in Hs).items())),
            "word_and_tape_pairs": check_gauge(G)}
        solve = support_solver(G)
        tasks = {
            "S3": [(((0,), (1,)), (1, 2))],
            "D4": [(((0,), (2,)), (1, 2, 3)), (((0,), (1,)), (1, 2)),
                   (((0, 1), (2, 3)), (1, 2))],
            "Q8": [(((0,), (4,)), (1, 2, 4, 7))],
        }
        for tables, budgets in tasks[name]:
            for r in budgets:
                series = solve(tables, r, range(1, 13))
                assert list(series.values()) == sorted(series.values())
                if name == "S3":
                    assert all(value == (1-Fraction(2, 3)**t)/2 for t, value in series.items())
                if name == "D4" and tables == ((0,), (2,)):
                    assert all(value == (1-Fraction(1, 2)**((t+int(r == 1))//2))/2
                               for t, value in series.items())
                if len(tables[0]) == 1:
                    pair = tuple(S[0] for S in tables)
                    reference[name, pair, r] = series
                    experiment = singleton_experiment(G, pair, 2, None)
                    baseline = bayes_risk((experiment,), r)
                else:
                    assert all(any(image(h, tables[0]) == tables[1] for h in H)
                               for H in Hs if len(G) // len(H) <= 2)
                    baseline = Fraction(1, 2)
                assert max(series.values()) <= baseline
                data["support"].append(dict(group=name, tables=tables, M=2, N=1, r=r,
                    subgroup=str(baseline), risks={str(t): str(v) for t, v in series.items()}))

    for name, pair, budgets in [
        ("S3", (0, 1), (1, 2)), ("D4", (0, 2), (1, 2, 3)),
        ("D4", (0, 1), (1, 2)), ("Q8", (0, 4), (1, 2, 4, 7)),
    ]:
        G = GROUPS[name]
        assert any((a[pair[0]], a[pair[1]]) == pair[::-1] for a in G)
        for M in (1, 2, 3):
            plans = [(1,), (1, 1)]
            if M == 2 and (name == "S3" or name == "D4" and pair == (0, 2)):
                plans.extend([(2,), (1, 2), (2, 1), (2, 2)])
            if name == "Q8":
                plans = [(1,)]
            trials = {T: singleton_experiment(G, pair, M, T)
                      for T in {None, *(t for plan in plans for t in plan)}}
            reduced = {T: drop_midpoints(x) if T == 2 and M == 2 else x
                       for T, x in trials.items()}
            for r in budgets:
                for plan in plans:
                    full = tuple(reduced[t] for t in plan)
                    risk = bayes_risk(full, r)
                    baseline = bayes_risk((trials[None],) * len(plan), r)
                    assert 0 <= risk <= baseline <= Fraction(1, 2)
                    if M == 2 and len(plan) == 1:
                        assert risk == reference[name, pair, r][plan[0]]
                        assert risk == bayes_risk((trials[plan[0]],), r)
                        checks += 1
                    data["finite"].append(dict(group=name, pair=pair, M=M, N=len(plan),
                        r=r, T=plan, risk=str(risk), subgroup=str(baseline),
                        channels=[len(trials[t][1]) for t in plan],
                        retained=[len(o) for _, o in full], gap=str(baseline-risk)))
            print(name, pair, M, "checked", flush=True)
    for name, tables, costs, M, T in [
        ("S3", ((0,), (1,)), (1, 3), 2, 2),
        ("S3", ((0,), (0, 1)), (2, 3), 2, 2),
        ("D4", ((0,), (0, 2)), (1, 1), 2, 1),
        ("D4", ((0,), (1,)), (1, 2), 3, 1),
        ("Q8", ((0,), (4,)), (2, 3), 2, 1),
    ]:
        for r in (1, 2):
            test = exact_lp(GROUPS[name], tables, costs, M, T, r)
            star = exact_lp(GROUPS[name], tables, costs, M, None, r)
            assert Fraction(test["risk"]) <= Fraction(star["risk"])
            data["lp"].append(dict(group=name, tables=tables, costs=costs, M=M,
                                   T=T, r=r, finite=test, subgroup=star))
    data["summary"] = dict(support_cases=sum(len(row["risks"]) for row in data["support"]),
                           finite_cases=len(data["finite"]), cross_checks=checks,
                           lp_pairs=len(data["lp"]),
                           strict_finite=sum(Fraction(row["gap"]) > 0 for row in data["finite"]))
    print(data["summary"])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
