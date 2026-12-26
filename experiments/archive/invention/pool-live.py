"""日历上的一次性归因、发现与执行。python -B -X utf8 experiments/archive/invention/pool-live.py"""

import json
import platform
import runpy
from collections import Counter, defaultdict
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import median


FIELD = runpy.run_path(str(Path(__file__).with_name("pool-field.py")))
P, VIEWS, CHANGES = (FIELD[k] for k in ("P", "VIEWS", "CHANGES"))
B = 8
ALL = frozenset(range(B))
SUPPORTS = tuple(map(frozenset, combinations(range(B), 4)))
SEED = 62179
LIMIT = (1 << B) * P
FINAL_BIAS = 2  # 旧控件参数。中转常量与队列归属均不交给发现算法。


class Job:
    """验收侧唯一拥有完整日历与已封存动作。选完最后一项才执行接力。"""
    def __init__(self, start, order, locks, tape):
        self.start, self.order = start, order
        self.locked = dict(zip(locks, tape[:len(locks)], strict=True))
        self.view = [0] * len(order)
        self.x = None
        self.days = None

    def change(self, i, view):
        assert i not in self.locked and self.x is None
        event = CHANGES[self.view[i]][view]
        self.view[i] = view
        return event

    def complete(self, buttons):
        assert self.x is None and len(buttons) == len(self.order)
        assert {i for i, y in enumerate(buttons) if y is None} == self.locked.keys()
        self.x = tuple(self.locked[i] if y is None else VIEWS[self.view[i]][y]
                       for i, y in enumerate(buttons))
        self.days = FIELD["dispatch"](self.start, self.x, FIELD["ROUTE"][:len(self.order)], self.order)

    def check(self, z, w):
        # 验收器检查旧约束，只释放中转匹配位。w 为相对起日星期的目标。
        assert self.days is not None
        mid, last = self.days
        self.days = None
        bias = FINAL_BIAS if len(self.order) == B else 1
        assert (last.weekday() - self.start.weekday() - bias) % P == sum(self.x) % P == z
        return (mid.weekday() - self.start.weekday()) % P == w


class Plan:
    """编译期固定的分区。事件之间唯一可写的记录是 step 的状态整数。"""
    def __init__(self, locks, frozen, live):
        self.locks = tuple(locks)
        self.blocks = tuple(tuple(sorted(s)) for s in (*frozen, *live))
        self.q, self.t, self.r = len(locks), len(frozen), len(live)
        self.parts = tuple((i,) for i in locks) + self.blocks
        self.open = tuple(i for block in self.blocks for i in block)
        self.n = n = len(self.open) + self.q
        assert sorted((*locks, *self.open)) == list(range(n)) and all(self.blocks)
        self.sign = [0] * n
        base = 1
        for j, block in enumerate(self.blocks):
            for i in block[int(j < self.t):]:
                self.sign[i], base = base, base * 2
        self.units = tuple(base * P**j for j in range(len(self.blocks)))
        self.size = base * P**len(self.blocks)
        self.local = {i: (u, sum(self.sign[k] for k in block))
                      for u, block in zip(self.units, self.blocks) for i in block}

    def initial(self, tape):
        assert len(tape) == self.n - self.r
        return sum(u * tape[self.q + j] for j, u in enumerate(self.units[:self.t]))

    def step(self, state, i, a, c):
        u, block_mask = self.local[i]
        mask = self.sign[i]
        if a < 0:
            state ^= mask
        old = state // u % P
        if not mask and a < 0:  # 首项省略了方向位，反转后整块重新定向。
            state ^= block_mask
            new = c - old
        else:
            new = old + (-c if state & mask else c)
        state += (new % P - old) * u
        assert 0 <= state < self.size
        return state

    def choose(self, state, tape, z, split=None):
        """返回末次按钮、用公共带和目标可重算的各部分原始和。"""
        d = self.q + self.t
        remain = (z - sum(tape[:d])) % P
        if split is None:
            goals = (remain,)
        else:
            # split 已扣掉第一组的提前提交。第二组由旧目标补齐。
            goals = (split, (remain - split) % P)
        assert len(goals) == self.r
        values = tape[:d] + goals
        buttons = [None] * self.n
        for j, (block, u) in enumerate(zip(self.blocks, self.units)):
            rhs = state // u % P
            if j >= self.t:
                rhs += goals[j - self.t]
            for i in block[1:]:
                buttons[i] = tape[d]
                rhs -= (-1 if state & self.sign[i] else 1) * tape[d]
                d += 1
            k = block[0]
            buttons[k] = (-rhs if state & self.sign[k] else rhs) % P
        assert d == len(tape)
        return tuple(buttons), values

    def projection(self, support):
        """当前分区能无歧义恢复的中转集合，按部分编号表示。"""
        if any(0 < len(support.intersection(part)) < len(part) for part in self.parts):
            return None
        return tuple(j for j, part in enumerate(self.parts) if part[0] in support)


def single(n, q, t):
    return Plan(tuple(range(q)), tuple((i,) for i in range(q, q + t)), (range(q + t, n),))


def focused(s):
    rest = sorted(ALL - s)
    return Plan(rest[:2], (s,), (rest[2:],))


def neighbors(items, k):
    """反射顺序枚举 k 元集，相邻两组只替换一项。"""
    if k == 0 or k == len(items):
        return [frozenset(items[:k])]
    head = neighbors(items[:-1], k)
    tail = neighbors(items[:-1], k - 1)
    return head + [s | {items[-1]} for s in reversed(tail)]


def schedule(mode):
    if mode == "轮换四站":
        # 任务编号决定方案，和隐藏线路、当前流、结算反馈均无关。
        plans = [focused(s) for s in SUPPORTS if 0 in s]
    elif mode == "轮换三站":
        reps = [s | {0} for s in neighbors(tuple(range(1, B)), 3)]
        plans = []
        for i in (*range(0, len(reps) - 1, 2), len(reps) - 2):
            a, b = reps[i:i+2]
            assert len(a & b) == 3
            plans.append(Plan(sorted(a ^ b), (a & b,), (ALL - (a | b),)))
        assert len(plans) == 18
    else:
        plans = [single(B, *mode)]
    result = []
    for plan in plans:
        assert plan.size <= LIMIT
        known = {s: proj for s in SUPPORTS if (proj := plan.projection(s)) is not None}
        result.append((plan, known))
    if isinstance(mode, str):
        assert set().union(*(set(known) for _, known in result)) == set(SUPPORTS)
    return result


def start_job(plan, order, rng, year):
    public, events, dates, late = rng
    start = date(year, 1, 1) + timedelta(days=dates.randrange(3 * 365))
    tape = tuple(public.randrange(P) for _ in range(plan.n - plan.r))
    task = Job(start, order, plan.locks, tape)
    state = plan.initial(tape)
    seq = list(plan.open)
    # 各站独立选取新布局。第二轮结束时每站累计变换独立均匀。
    for _ in range(2):
        events.shuffle(seq)
        for i in seq:
            state = plan.step(state, i, *task.change(i, events.randrange(2 * P)))
    z = late.randrange(P)
    return task, state, tape, z


def streams(seed):
    return tuple(Random(seed + 1000003 * j) for j in range(4))


def learn(plans, order, rng):
    # 候选包括中转星期的七种常量偏移。直到执行完毕才抽中转目标。
    candidates = {s: set(range(P)) for s in SUPPORTS}
    trace = {}
    hits = 0
    cap = len(plans) * 96
    for i in range(cap):
        plan, known = plans[i % len(plans)]
        task, state, tape, z = start_job(plan, order, rng, 2017)
        buttons, values = plan.choose(state, tape, z)
        task.complete(buttons)
        w = rng[-1].randrange(P)
        hit = task.check(z, w)
        hits += int(hit)
        # 学习器从不接收验收器的 x、布局、实际日期或真实顺序。
        for s, indices in known.items():
            offset = (w - sum(values[j] for j in indices)) % P
            if hit:
                candidates[s].intersection_update((offset,))
            else:
                candidates[s].discard(offset)
        remain = sum(map(len, candidates.values()))
        assert remain
        if i + 1 in (1, 10, 35, 70, 96, 350, 700, 1400) or remain == 1:
            trace[i + 1] = remain
        if remain == 1:
            answer = next((s, next(iter(v))) for s, v in candidates.items() if v)
            return answer, i + 1, hits, trace
    return None, cap, hits, trace


def discover():
    rows, learned = {}, {}
    for m, mode in enumerate(((0, 0), (1, 0), (2, 1), "轮换四站", (5, 2), "轮换三站")):
        plans = schedule(mode)
        solved, counts, traces, hits = 0, [], [], 0
        for j, support in enumerate(SUPPORTS):
            order = route(support)
            ans, n, good, trace = learn(plans, order, streams(SEED + 1000 * m + j))
            counts.append(n)
            traces.append(trace)
            hits += good
            if ans is not None:
                assert ans == (support, 1)
                solved += 1
                if mode == "轮换四站":
                    learned[support] = ans
        plan, known = plans[0]
        assert solved == (len(SUPPORTS) if known else 0)
        rows[str(mode)] = dict(提前=plan.q, 状态=plan.size, 周期=len(plans), 单笔可问四站数=len(known),
                              识别正确=solved, 总任务=sum(counts), 命中位为真=hits,
                              任务数最小中位最大=(min(counts), median(counts), max(counts)),
                              各线路任务数=counts, 首线路剩余候选=traces[0])
    return rows, learned


def route(support):
    # 各线路只改变队列所属组，时区路线与组内相对顺序沿用八地例。
    return tuple(i for keep in (True, False) for i in FIELD["ORDER"] if (i in support) == keep)


def deploy(learned):
    results = {}
    for m, name in enumerate(("学习后双目标", "盲选固定四站", "改指定已锁项", "改指定预留项")):
        wins = total = 0
        for j, s in enumerate(SUPPORTS):
            rng = streams(SEED + 10000 + 1000 * m + j)
            prefix, intercept = learned[s] if m != 1 else (SUPPORTS[0], 1)
            a, b, c, d = sorted(prefix)
            locks = (b, c, d) if m == 3 else (a, b, c)
            plan = Plan(locks, (), (prefix.difference(locks), ALL - prefix))
            assert plan.size == 1568
            for _ in range(98):
                task, state, tape, z = start_job(plan, route(s), rng, 2022)
                w = rng[-1].randrange(P)
                # 普通新请求给中转星期。改派请求以指定队列 a 的等待天数取代中转。
                split = (w - intercept - sum(tape[:3])) % P if m < 2 else w
                buttons, _ = plan.choose(state, tape, z, split)
                task.complete(buttons)
                hit = task.check(z, w)
                wins += int(hit if m < 2 else task.x[a] == w)
                total += 1
        if m in (0, 3):
            assert wins == total
        results[name] = dict(状态=plan.size, 总任务=total, 旧成功=total, 新成功=wins)
    return results


@lru_cache(maxsize=None)
def profile(points):
    """逐方向数后验票数，确定方向给满分，其余按最大票数计。"""
    certain = best = 0
    for a, b, c in product(range(P), repeat=3):
        if a == b == c == 0:
            continue
        freq = Counter((a * i + b * j + c * k) % P for i, j, k in points)
        assert len(freq) in (1, P) and len(set(freq.values())) == 1
        certain += int(len(freq) == 1)
        best += max(freq.values())
    return certain, best


def exact(plan):
    """四站缩例。逐词旧均匀性及固定公带下所有终态的精确后验。"""
    start, order = date(2024, 3, 30), (2, 0, 3, 1)
    for z in range(P):
        seen = set()
        for tape in product(range(P), repeat=3):
            task = Job(start, order, plan.locks, tape)
            state = plan.initial(tape)
            for i in (*plan.open, *reversed(plan.open)):
                view = (task.view[i] + 7 + 2 * i) % (2 * P)
                state = plan.step(state, i, *task.change(i, view))
            buttons, parts = plan.choose(state, tape, z)
            task.complete(buttons)
            task.check(z, 0)
            assert parts == tuple(sum(task.x[i] for i in block) % P for block in plan.parts)
            seen.add(task.x)
        assert len(seen) == P**3

    tape, z = (1, 3, 6), 4
    posterior = defaultdict(Counter)
    for views in product(range(2 * P), repeat=len(plan.open)):
        task = Job(start, order, plan.locks, tape)
        state = plan.initial(tape)
        for i, view in zip(plan.open, views, strict=True):
            state = plan.step(state, i, *task.change(i, view))
        buttons, _ = plan.choose(state, tape, z)
        task.complete(buttons)
        # 在验收器读出反馈之前，按报告者可见信息分桶。
        posterior[state, buttons][task.x[:3]] += 1
        task.check(z, 0)
    assert len(posterior) == plan.size
    k = plan.q + plan.t
    best = 0
    for hist in posterior.values():
        assert len(hist) == P**(3 - k) and len(set(hist.values())) == 1
        certain, wins = profile(tuple(sorted(hist)))
        assert certain == P**k - 1
        best += wins * next(iter(hist.values()))
    count = (2 * P)**len(plan.open)
    prob = Fraction(best, count * (P**3 - 1))
    assert prob == rate(k, 3)
    return dict(提前=plan.q, 预抽块数=plan.t, 预抽块=plan.blocks[:plan.t], 状态=plan.size,
                均匀检验任务数=P**4, 后验任务数=count, 确定方向=certain, 总方向=P**3 - 1,
                最佳正确率=str(prob))


def rate(k, h):
    return Fraction(1, P) + Fraction(P - 1, P) * Fraction(P**k - 1, P**h - 1)


def thresholds():
    rows = []
    for q in range(B):
        t = max(j for j in range(B - q) if single(B, q, j).size <= LIMIT)
        rows.append(dict(提前=q, 预抽块数=t, 状态=single(B, q, t).size, 可读维数=q+t,
                         均匀方向正确率=str(rate(q+t, B-1)), 全读状态=2 * P**(B-q),
                         双目标最少状态=4*P**2 * 2**(B-q-2) if q <= B-2 else None))
    return rows


def main():
    cases = [single(4, q, t) for q in range(4) for t in range(4-q)]
    cases.append(Plan((), ((0, 2),), ((1, 3),)))
    exact_rows = [exact(plan) for plan in cases]
    discovery, learned = discover()
    result = dict(Python=platform.python_version(), tzdata=FIELD["tzdata"].__version__, 种子=SEED,
                  预算=LIMIT, 四站穷举=exact_rows, 八站理论=thresholds(),
                  隐藏线路顺序=[route(s) for s in SUPPORTS], 八站发现=discovery,
                  新批次执行=deploy(learned))
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, item in discovery.items():
        print(name, item["识别正确"], item["任务数最小中位最大"])
    print(result["新批次执行"])


if __name__ == "__main__":
    main()
