"""无序分层树的精确覆盖枚举。仅需 Python 3.9+ 标准库。"""

import json
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def shapes(d, n):
    """树为子树的有序规范元组。() 是叶。保留一元节点。"""
    if d == 0:
        return ((),) if n == 1 else ()
    options = [(i, s) for i in range(1, n + 1) for s in shapes(d - 1, i)]

    def choose(left, start):
        if not left:
            yield ()
            return
        for j in range(start, len(options)):
            size, s = options[j]
            if size > left:
                break
            for tail in choose(left - size, j):
                yield (s,) + tail

    return tuple(choose(n, 0))


@lru_cache(None)
def fits(t, s):
    """根与每条边严格保持。用二分匹配处理同层兄弟间的单射。"""
    if not t:
        return not s
    if len(t) > len(s):
        return False
    owner = {}

    def augment(i, seen):
        for j, child in enumerate(s):
            if j in seen or not fits(t[i], child):
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(augment(i, set()) for i in range(len(t)))


def universal(d, n):
    return 1 if d == 0 else sum(universal(d - 1, n // i) for i in range(1, n + 1))


def pack(rows, k):
    """精确求 max sum y_t, sum_{t in row} y_t <= 1。字典单纯形法，Bland 规则。"""
    nonbasic = list(range(k))
    basic = list(range(k, k + len(rows)))
    a = [[F((mask >> t) & 1) for t in nonbasic] + [F(1)] for mask in rows]
    a.append([F(-1)] * k + [F(0)])
    while True:
        j = min((j for j in range(k) if a[-1][j] < 0), key=nonbasic.__getitem__, default=None)
        if j is None:
            break
        i = min((i for i in range(len(rows)) if a[i][j] > 0),
                key=lambda i: (a[i][-1] / a[i][j], basic[i]))
        pivot = a[i][j]
        a[i][j] = F(1)
        a[i] = [v / pivot for v in a[i]]
        for r, row in enumerate(a):
            if r != i and row[j]:
                scale, row[j] = row[j], F(0)
                a[r] = [v - scale * u for v, u in zip(row, a[i])]
        basic[i], nonbasic[j] = nonbasic[j], basic[i]
    value = a[-1][-1]
    y = {t: a[i][-1] / value for i, t in enumerate(basic) if t < k and a[i][-1]}
    x = {rows[h - k]: a[-1][j] / value for j, h in enumerate(nonbasic) if h >= k and a[-1][j]}
    return 1 / value, x, y


def solve(d, n, budget):
    targets, hosts = shapes(d, n), shapes(d, budget)
    witness = {}
    for s in hosts:
        mask = sum(1 << t for t, target in enumerate(targets) if fits(target, s))
        witness.setdefault(mask, s)
    maximal = []
    for m in sorted(witness, key=lambda m: -bin(m).count("1")):
        if not any(m | r == r for r in maximal):
            maximal.append(m)
    alpha, x, y = pack(maximal, len(targets))
    # 独立于基的最优性证书，对所有目标与全部原始掩码验证上下界。
    assert sum(x.values()) == sum(y.values()) == 1 and min(*x.values(), *y.values()) > 0
    assert min(sum(w for m, w in x.items() if m >> t & 1) for t in range(len(targets))) == alpha
    assert max(sum(w for t, w in y.items() if m >> t & 1) for m in witness) == alpha
    assert (alpha == 1) == (budget == universal(d, n))
    return dict(budget=budget, hosts=len(hosts), masks=len(witness), maximal=len(maximal),
                alpha=str(alpha), logger=[[witness[m], str(w)] for m, w in x.items()],
                adversary=[[targets[t], str(w)] for t, w in y.items()])


def main():
    results = []
    for d in (2, 3):
        for n in range(1, 6):
            u = universal(d, n)
            runs = [solve(d, n, b) for b in range(n, u + 1)]
            print(d, n, len(shapes(d, n)), u, [r["alpha"] for r in runs], flush=True)
            results.append(dict(d=d, n=n, targets=len(shapes(d, n)), U=u, runs=runs))
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
