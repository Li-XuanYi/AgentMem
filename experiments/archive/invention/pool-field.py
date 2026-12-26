"""八地排程实验。运行 python -B -X utf8 experiments/archive/invention/pool-field.py。"""

from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from itertools import product
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo, reset_tzpath
import json
import platform

import tzdata


# 强制使用本地 tzdata 包，避免系统时区数据库改变结果。
reset_tzpath(())
P = 7
ZONES = ("Asia/Tokyo", "Australia/Sydney", "Europe/Berlin", "America/New_York",
         "America/Los_Angeles", "Pacific/Auckland", "Asia/Kolkata", "Asia/Dubai")
ROUTE = tuple(map(ZoneInfo, ZONES))
ORDER = (5, 2, 7, 0, 3, 6, 1, 4)
UTC = timezone.utc
DAY = timedelta(days=1)
SEED = 191631
NAMES = ("合并", "独立预抽", "完整", "仅末站旧记录")


def dispatch(start, delays, route=ROUTE, order=ORDER, business=False):
    """按当地日历进行接力。输入为各队列在首次可接单日之后再等几天。"""
    instant = datetime.combine(start, time(0), UTC)
    sent = []
    for zone, i in zip(route, order, strict=True):
        here = instant.astimezone(zone)
        d = here.date() + (DAY if here.time() > time(9) else timedelta())
        d += timedelta(days=delays[i])
        if business:
            while d.weekday() >= 5:
                d += DAY
        instant = datetime.combine(d, time(9), zone)
        sent.append(d)
    return sent[len(sent) // 2 - 1], sent[-1]


def observe(start, x, **kwargs):
    return tuple((d.weekday() - start.weekday()) % P for d in dispatch(start, x, **kwargs))


def fit(samples, width):
    """两列实际星期输出一并消元。不给排程次序、地点或日期规则。"""
    rows = [[1, *x, *out] for x, out in samples]
    for k in range(width + 1):
        p = next((j for j in range(k, len(rows)) if rows[j][k]), None)
        if p is None:
            raise ValueError("校准设计秩不足")
        rows[p], rows[k] = rows[k], rows[p]
        inv = pow(rows[k][k], -1, P)
        rows[k] = [(v * inv) % P for v in rows[k]]
        for j, row in enumerate(rows):
            if j != k and row[k]:
                rows[j] = [(a - row[k] * b) % P for a, b in zip(row, rows[k])]
    if any(any(row) for row in rows[width + 1:]):
        raise ValueError("校准数据不满足仿射关系")
    return tuple(tuple(r[-2 + j] for r in rows[:width + 1]) for j in (0, 1))


def calibrate(rng, n, **kwargs):
    def sample(year, days):
        start = date(year, 1, 1) + timedelta(days=rng.randrange(days))
        x = tuple(rng.randrange(P) for _ in range(n))
        return x, observe(start, x, **kwargs)

    model = fit([sample(2000, 3652) for _ in range(24)], n)
    for _ in range(512):
        x, out = sample(2010, 3652)
        pred = tuple(sum(a * b for a, b in zip(row, (1, *x))) % P for row in model)
        if out != pred:
            raise ValueError("异年检验失败，禁止压缩")
    return model


def buttons(today, reverse):
    """7 个时延选项，按预览日期的星期几正序或逆序显示。值为天数。"""
    return tuple(sorted(range(P), key=lambda k: (today + timedelta(days=k)).weekday(),
                        reverse=reverse))


def detect(old, new):
    if sorted(old) != list(range(P)) or sorted(new) != list(range(P)):
        raise ValueError("非完整菜单")
    perm = tuple(new.index(k) for k in old)
    c = perm[0]
    for a in (1, -1):
        if all((a * i + c) % P == v for i, v in enumerate(perm)):
            return a, c
    raise ValueError("重排超出平移与反序")


# 所有可能的通用界面布局和事件表。部署前确定，内容与试次无关。
VIEWS = tuple(buttons(date(2001, 1, 1) + k * DAY, desc)
              for desc in (False, True) for k in range(P))
CHANGES = tuple(tuple(detect(a, b) for b in VIEWS) for a in VIEWS)


class Job:
    """验收器的在途界面。记录器只收变更通知，不能查询界面。"""
    def __init__(self, start, route=ROUTE, order=ORDER):
        self.start, self.route, self.order = start, route, order
        self.visible = [0] * len(order)

    def commit(self, actions):
        if self.visible is None:
            raise RuntimeError("已经提交")
        x = tuple(VIEWS[v][y] for v, y in zip(self.visible, actions, strict=True))
        self.visible = None
        return x, dispatch(self.start, x, self.route, self.order)


class Recorder:
    """实例只含静态程序与拟合参数。唯一可变的记录是外部传入、返回的非负整数。"""
    def __init__(self, model, mode):
        self.mode = mode
        self.n = n = len(model[0]) - 1
        self.bias = tuple(r[0] for r in model)
        cols = tuple(zip(*(r[1:] for r in model)))
        types = sorted(set(cols), key=lambda c: -int(all(c)))
        if len(types) != 2 or not all(types[0]) or not any(types[1]):
            raise ValueError("这个编译器只接受两类列且有公共支点")
        self.units = types
        self.T, self.B = (tuple(i for i, c in enumerate(cols) if c == t) for t in types)
        self.pivot, self.anchor = self.T[0], self.B[0]
        self.other = tuple(i for i in range(n) if i != self.pivot)
        self.free = tuple(i for i in self.other if i != self.anchor)
        if mode == "独立预抽":
            signs = (self.pivot,)
        elif mode == "合并":
            signs = (self.pivot, *self.free)
        else:
            signs = tuple(range(n))
        self.mask = tuple((1 << signs.index(i)) if i in signs else 0 for i in range(n))
        self.flip_B = sum(self.mask[i] for i in self.B)
        self.base = 1 << len(signs)
        self.digits = {"合并": 2, "仅末站旧记录": 1}.get(mode, n)
        self.size = self.base * P ** self.digits
        self.scale = tuple(self.base * P**i for i in range(n))
        if mode == "仅末站旧记录" and any(c[-1] != 1 for c in cols):
            raise ValueError("旧记录只支持末站列全为 1 的情形")

    def initial(self, tape):
        if self.mode == "合并":
            return tape[0] * self.scale[1]
        if self.mode == "独立预抽":
            return sum(r * self.scale[i] for i, r in zip(self.other, tape, strict=True))
        return 0

    def step(self, state, i, a, c):
        # 局部两组基线按七进制独立改写一个地址。
        if a == -1:
            state ^= self.mask[i]
        if self.mode in ("独立预抽", "完整"):
            unit = self.scale[i]
            old = (state // unit) % P
            return state + ((a * old + c) % P - old) * unit
        # 只更新当前块在方向校正后的总偏移。
        unit = self.scale[int(self.mode == "合并" and i in self.B)]
        old = (state // unit) % P
        if self.mode == "合并" and i == self.anchor and a == -1:
            # 先乘新方向，再同时翻转整条等式，使锚点方向重新为正。
            state ^= self.flip_B
            new = c - old
        else:
            new = old + (-c if state & self.mask[i] else c)
        return state + (new % P - old) * unit

    def select(self, state, tape, weekday, j, target):
        if j not in (0, 1) or target not in range(P):
            raise ValueError("请求超出编译范围")
        sign = tuple(-1 if state & v else 1 for v in self.mask)
        loc = tuple((state // u) % P for u in self.scale[:self.digits])
        a, b = self.units[0][j], self.units[1][j]
        z = (target - weekday - self.bias[j]) % P
        y = [0] * self.n
        if self.mode in ("完整", "独立预抽"):
            for i, value in zip(self.other, tape, strict=True):
                y[i] = value
            y[self.pivot] = ((z - b * sum(y[i] for i in self.B)) * pow(a, -1, P)
                             - sum(y[i] for i in self.T)) % P
            if self.mode == "独立预抽":
                for i in self.other:
                    y[i] = loc[i]
                y[self.pivot] = (sign[self.pivot] * y[self.pivot] + loc[self.pivot]) % P
                return tuple(y)
            return tuple((s * v + t) % P for s, v, t in zip(sign, y, loc))

        if self.mode == "合并":
            for i, value in zip(self.free, tape[1:], strict=True):
                y[i] = value
            y[self.anchor] = (loc[1] - sum(sign[i] * y[i] for i in self.B)) % P
            rhs = (z - b * tape[0]) * pow(a, -1, P) + loc[0]
        else:
            # 旧记录只有总偏移。中转请求缺一个量，取后半段偏移为零。
            for i, value in zip(self.other, tape, strict=True):
                y[i] = value
            rhs = (z - b * sum(sign[i] * y[i] for i in self.B)) * pow(a, -1, P) + loc[0]
        y[self.pivot] = sign[self.pivot] * (rhs - sum(sign[i] * y[i] for i in self.T)) % P
        return tuple(y)


def update(jobs, recs, states, i, view):
    old = jobs[0].visible[i]
    a, c = CHANGES[old][view]
    for k, rec in enumerate(recs):
        jobs[k].visible[i] = view
        states[k] = rec.step(states[k], i, a, c)
        assert 0 <= states[k] < rec.size
    return a, c


def stream_test(recs):
    event = [Random(SEED + 83 * i) for i in range(len(ORDER))]
    mixer, public, late = (Random(SEED + offset) for offset in (997, 998, 999))
    counts = {k: [[0, 0], [0, 0]] for k in NAMES}
    events, goals, runs = Counter(), Counter(), []
    offset_changes = interleaves = 0
    sample = None
    for length, repeats in ((512, 140), (2048, 56), (16384, 14)):
        wins = Counter()
        for rep in range(repeats):
            start = date(2020, 1, 1) + timedelta(days=mixer.randrange(2130))
            jobs = [Job(start) for _ in recs]
            tape = tuple(public.randrange(P) for _ in range(len(ORDER) - 1))
            states = [r.initial(tape) for r in recs]
            clocks = [datetime(2010, 1, 1, tzinfo=UTC)] * len(ORDER)
            offsets = [None] * len(ORDER)
            # 各站独立历史时钟。按轮随机交织，不把时间戳交给记录器。
            sequence = list(range(len(ORDER)))
            for _ in range(length):
                mixer.shuffle(sequence)
                for station in sequence:
                    rng = event[station]
                    # 约百分之一的更新相隔几天，覆盖停更后恢复的场景。
                    ceiling = 7 * 1440 if rng.randrange(100) == 0 else 420
                    clocks[station] += timedelta(minutes=rng.randint(1, ceiling))
                    local = clocks[station].astimezone(ROUTE[station])
                    off = local.utcoffset()
                    offset_changes += int(offsets[station] is not None and offsets[station] != off)
                    offsets[station] = off
                    view = local.weekday() + P * rng.getrandbits(1)
                    events[update(jobs, recs, states, ORDER[station], view)] += 1
                    interleaves += 1
            assert max(clocks).date() < start
            # 仅此处取请求。各组得到相同预约的星期和站点，目标不依赖公带。
            j = late.randrange(2)
            appointment = start + timedelta(days=63 + late.randrange(P))
            target = appointment.weekday()
            goals[j, target] += 1
            actual = {}
            for r, state, job in zip(recs, states, jobs, strict=True):
                y = r.select(state, tape, start.weekday(), j, target)
                x, dates = job.commit(y)
                ok = dates[j].weekday() == target
                counts[r.mode][j][int(ok)] += 1
                wins[r.mode] += int(ok)
                actual[r.mode] = dict(按钮=y, 选择天数=x, 发出日=[str(d) for d in dates])
            assert actual["独立预抽"] == actual["完整"]
            assert all(job.visible is None for job in jobs)
            if length == 16384 and j == 0 and sample is None:
                sample = dict(起日=str(start), 预约日=str(appointment), 站点=j, 星期=target, 执行=actual)
        runs.append(dict(单站更新=length, 批次=repeats, 成功次数=dict(wins)))
    assert len(goals) == 14 and len(events) == 14, (goals, events)
    assert all(sum(c[0] for c in counts[k]) == 0 for k in NAMES[:3])
    return dict(各长度=runs, 各站先失败后成功=counts, 总事件=interleaves, 跨时区偏移变化=offset_changes,
                事件直方图={str(k): v for k, v in sorted(events.items())},
                请求直方图={str(k): v for k, v in sorted(goals.items())}, 样例=sample)


def exact_test():
    """四站缩例。每份公带、每个请求均从头新建任务，绝不再次提交。"""
    route, order = ROUTE[:4], (2, 0, 3, 1)
    model = calibrate(Random(SEED + 19), 4, route=route, order=order)
    recs = [Recorder(model, k) for k in NAMES[:3]]
    start = date(2024, 3, 30)
    summary = {}
    for j, target in product(range(2), range(P)):
        hist = [Counter() for _ in recs]
        for tape in product(range(P), repeat=3):
            jobs = [Job(start, route, order) for _ in recs]
            states = [r.initial(tape) for r in recs]
            for i, v in ((2, 12), (3, 8), (1, 13), (0, 4), (1, 6), (1, 9), (3, 3)):
                update(jobs, recs, states, i, v)
            for h, r, s, job in zip(hist, recs, states, jobs):
                x, dates = job.commit(r.select(s, tape, start.weekday(), j, target))
                assert dates[j].weekday() == target
                h[x] += 1
        assert hist[0] == hist[1] == hist[2] and len(hist[0]) == P**3
        assert set(hist[0].values()) == {1}
        summary[str((j, target))] = len(hist[0])
    return dict(每目标不同合格解=summary, 每解出现次数=1, 单独新建任务数=14 * P**3 * len(recs))


def failure_test(recs):
    cases = {}
    identity = tuple(range(P))
    for name, trial in (
        ("单交换", lambda: detect(identity, (1, 0, 2, 3, 4, 5, 6))),
        ("少一天", lambda: detect(identity, identity[:-1])),
        ("未知站", lambda: recs[0].select(0, (0,) * 7, 0, 2, 0)),
        ("非法星期", lambda: recs[0].select(0, (0,) * 7, 0, 0, 7)),
    ):
        try:
            trial()
        except ValueError as e:
            cases[name] = str(e)
        else:
            raise AssertionError(name)
    # 别的线路在英国换夏令时前后甚至不能用单一仿射规则表示。
    route = (ZoneInfo("UTC"), ZoneInfo("Europe/London"))
    day = date(2024, 3, 30)
    dates = [dispatch(day, (k, 0), route, (0, 1))[-1] for k in range(3)]
    deltas = [(d - day).days for d in dates]
    second = (deltas[2] - 2 * deltas[1] + deltas[0]) % P
    assert second
    try:
        calibrate(Random(SEED + 20), 2, route=route, order=(0, 1))
    except ValueError as e:
        cases["伦敦换时线路"] = str(e)
    else:
        raise AssertionError("未拒绝非仿射线路")
    failures = 0
    request = Random(SEED + 21)
    for _ in range(700):
        start = date(2024, 1, 1) + timedelta(days=request.randrange(366))
        x = tuple(request.randrange(P) for _ in ORDER)
        out = observe(start, x, business=True)
        r = recs[0]
        pred = tuple((r.bias[j] + r.units[0][j] * sum(x[i] for i in r.T)
                      + r.units[1][j] * sum(x[i] for i in r.B)) % P for j in (0, 1))
        failures += int(out != pred)
    assert failures
    return dict(主动拒绝=cases, 伦敦日期=list(map(str, dates)), 伦敦相对天数=deltas,
                二阶差分模七=second, 改工作日后至少一站预测错误=failures, 工作日样本=700)


def main():
    model = calibrate(Random(SEED + 17), len(ORDER))
    recs = [Recorder(model, k) for k in NAMES]
    result = dict(Python=platform.python_version(), tzdata=tzdata.__version__, 种子=SEED,
                  路线=ZONES, 依次访问的队列=ORDER, 校准=24, 跨年验证=512,
                  拟合参数首项常数=model, T=recs[0].T, B=recs[0].B,
                  状态上限={r.mode: dict(状态=r.size, 位=(r.size - 1).bit_length()) for r in recs},
                  负例=failure_test(recs), 四站穷举=exact_test(), 八站流=stream_test(recs))
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["状态上限"], result["八站流"]["各站先失败后成功"])


if __name__ == "__main__":
    main()
