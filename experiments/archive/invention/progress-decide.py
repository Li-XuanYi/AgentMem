"""在 transport-paired 的 3104 项上比较等费的单程序决策。

运行 python -X utf8 experiments/archive/invention/progress-decide.py
旧日志仅用于复核。独立实验通过已验证的二项通道生成新的计数。
"""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import platform
import runpy
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.special import gammaln, xlogy


HERE = Path(__file__).parent
BASE = runpy.run_path(str(HERE / "transport-paired.py"))
TABLES = np.arange(1 << 15)
BITS = 1 << np.arange(15)
REWARD = ((TABLES[:, None] & BITS) > 0).astype(float)
SEEDS = list(range(43701, 43709))
PILOT, EXTRA, ROUNDS = 40, 20, 3
COST = 12 * EXTRA // ROUNDS
assert COST * ROUNDS == 12 * EXTRA and COST % 2 == 0
PLAN_DROP = 32.0
TOL = 1.e-11
OPTIONS = ("single", "fixed", "mixed")


def read_experiment():
    """独立复算真表，校验单探针和双探针在记录中的编号与每行输入。"""
    data = json.loads((HERE / "transport-paired.json").read_text(encoding="utf8"))
    X, y, cal, train, test = BASE["split_digits"]()
    for key, ids in zip(("cal", "train", "test"), (cal, train, test)):
        assert ids.tolist() == data[key]
    T, physical, experiment = BASE["calibrate"](X[cal])
    assert json.loads(json.dumps(experiment)) == data["calibration"]
    sig, menu, controllers, old = BASE["compile_probes"](T)
    assert old == data["old"] == 2
    assert [{k: v for k, v in a.items() if k != "p"} for a in menu] == data["arms"]
    truth = np.array(data["distributions"]["1x4"]["tables"])
    for fold in range(16):
        centers = X[train[:, :, fold]]
        correct = BASE["audit"](centers, 1, physical, T, X[test], y[test], 7940 + fold)
        four = correct[:776].reshape(194, 4, 15).all(axis=1) @ BITS
        assert np.array_equal(four, truth.reshape(16, 194)[fold])
    assert len(truth) == len(data["logs"]) == 3104
    return data, truth, sig, menu, old, controllers


def log_grid(p, n):
    h = np.arange(n + 1)
    return xlogy(h, p[..., None]) + xlogy(n - h, 1 - p[..., None])


def binomial(p, n):
    h = np.arange(n + 1)
    log_comb = gammaln(n + 1) - gammaln(h + 1) - gammaln(n - h + 1)
    q = np.exp(log_grid(p, n) + log_comb)
    assert np.allclose(q.sum(axis=-1), 1, atol=1.e-12, rtol=0)
    return q / q.sum(axis=-1, keepdims=True)


def posterior(ll):
    top = ll.max()
    assert np.isfinite(top)
    w = np.exp(ll - top)
    return w / w.sum()


def best_mask(scores, tol=TOL):
    return int(BITS[scores >= scores.max() - tol].sum())


def final(ll):
    w = posterior(ll)
    q = w @ REWARD
    return best_mask(q), float(1. - w[0] - q.max())


def evaluate(f, actions):
    return (int(f) & actions).bit_count() / actions.bit_count()


class Design:
    """仅使用公开程序的二项通道。每次决策前均保留 32768 个对数似然。"""

    def __init__(self, sig, menu, old):
        self.p = np.stack([m["p"] for m in menu])
        self.machine = np.array([m["machine"] for m in menu])
        self.arity = np.array([m["r"] for m in menu])
        self.n = COST // self.arity
        self.single = np.flatnonzero((self.machine == old) & (self.arity == 1))
        assert len(self.single) == 12
        self.code = sig["one"]
        _, first = np.unique(self.code, return_index=True)
        P = self.p[np.ix_(self.single, first)]
        assert np.array_equal(self.p[self.single], P[:, self.code])
        self.logs = {n: log_grid(P, n).transpose(0, 2, 1).copy()
                     for n in (PILOT, PILOT + EXTRA)}

        # 同一分布、同一计费的重复探针只算一次。优先选旧机，便于做配对对照。
        priority = sorted(range(len(menu)), key=lambda a: (self.machine[a] != old,
                                                           self.arity[a], a))
        unique = {}
        for a in priority:
            unique.setdefault((self.arity[a], self.p[a].tobytes()), a)
        del priority
        self.arms = np.array(list(unique.values()))
        arity, machine = self.arity[self.arms], self.machine[self.arms]
        self.pools = {"single": np.flatnonzero(arity == 1),
                      "fixed": np.flatnonzero(machine == old),
                      "mixed": np.arange(len(self.arms))}
        self.counts = np.empty((len(menu), len(TABLES)), dtype=np.uint8)
        self.like, self.kernel, self.cdf = {}, {}, {}
        self.sizes = np.array([m["size"] for m in menu]) + 100 * self.arity
        for m in menu:
            a, size = m["id"], m["size"]
            self.counts[a] = np.rint(self.p[a] * size)
            assert np.array_equal(self.counts[a] / size, self.p[a])
            key = self.sizes[a]
            if key not in self.kernel:
                levels = np.arange(size + 1) / size
                n = int(self.n[a])
                self.kernel[key] = binomial(levels, n)
                self.like[key] = log_grid(levels, n).T.copy()
                cdf = self.kernel[key].cumsum(axis=1)
                cdf[:, -1] = 1
                self.cdf[key] = cdf
            assert self.kernel[key].shape[1] == self.n[a] + 1

    def pilot(self, hits, n):
        return self.logs[n][np.arange(12), hits].sum(axis=0)[self.code]

    def plan(self, ll, mode):
        """最大化单个等费批次后的期望最优成功率。尾部仅在本步规划中暂略。"""
        top = ll.max()
        keep = np.flatnonzero(ll >= top - PLAN_DROP)
        w = np.exp(ll[keep] - top)
        denom = np.exp(ll - top).sum()
        omitted = max(0., float(1 - w.sum() / denom))
        if np.bitwise_and.reduce(keep) or not keep[-1]:
            return None, 0., omitted
        w /= denom
        joint = w[:, None] * REWARD[keep]
        value = joint.sum(axis=0).max()
        if w.sum() - value <= TOL:
            return None, 0., omitted
        pool = self.pools[mode]
        arms = self.arms[pool]
        levels = self.counts[np.ix_(arms, keep)]
        gains = np.zeros(len(arms))
        # 先按成功概率分桶，后乘以二项分布。该分桶对保留行是精确的。
        for size in np.unique(self.sizes[arms]):
            idx = np.flatnonzero(self.sizes[arms] == size)
            K = self.kernel[size]
            q = levels[idx]
            active = q.min(axis=1) != q.max(axis=1)
            if not active.any():
                continue
            idx, q = idx[active], q[active]
            if len(keep) <= 48:
                predicted = K[q].transpose(0, 2, 1) @ joint
            else:
                z = (q + np.arange(len(idx))[:, None] * len(K)).ravel()
                grouped = np.empty((len(idx) * len(K), 15))
                for j, u in enumerate(joint.T):
                    grouped[:, j] = np.bincount(z, weights=np.tile(u, len(idx)),
                                                minlength=len(grouped))
                predicted = K.T @ grouped.reshape(len(idx), len(K), 15)
            gains[idx] = predicted.max(axis=2).sum(axis=1) - value
        if gains.max() <= TOL:
            return None, 0., omitted
        best = np.flatnonzero(gains >= gains.max() - TOL)[0]
        return int(arms[best]), float(gains[best]), omitted

    def run(self, ll, mode, observe, cache):
        trace = []
        for r in range(ROUNDS):
            key = (mode, tuple(trace))
            if key not in cache:
                cache[key] = self.plan(ll, mode)
            a, gain, omitted = cache[key]
            if a is None:
                # 收益小于数值阈值时，仍花完预算，轮换测一个旧机单探针。
                a = int(self.single[r])
            h = observe(a, r)
            trace.append((a, h, gain, omitted))
            ll = ll + self.like[self.sizes[a]][h, self.counts[a]]
        return ll, trace

    def validate(self, ll):
        """用全表、无分桶的暴力公式随机复核规划器。"""
        a, gain, omitted = self.plan(ll, "mixed")
        w = posterior(ll)
        joint = w[:, None] * REWARD
        value = joint.sum(axis=0).max()
        gains = {}
        for b in self.arms:
            y = self.kernel[self.sizes[b]][self.counts[b]].T @ joint
            gains[b] = y.max(axis=1).sum() - value
        approx = 0 if a is None else gains[a]
        assert abs(gain - approx) <= 2 * omitted + 2.e-11
        assert max(gains.values()) - approx <= 2 * omitted + 3.e-11
        return dict(probe=a, gain=gain, brute_force_gain=float(max(gains.values())),
                    omitted=omitted)


def groups(sig, truth):
    all_eq = BASE["equivalence"](sig, truth, TABLES)
    real_eq = BASE["equivalence"](sig, truth, np.unique(truth))
    masks = BASE["subsets"](all_eq)
    masks["observed_switching"] = BASE["subsets"](real_eq)["switching_needed"]
    for name in ("one", "fixed_two", "two"):
        code = sig[name]
        common = np.full(code.max() + 1, 32767)
        np.bitwise_and.at(common, code, TABLES)
        masks["no_safe_" + name] = (truth > 0) & (common[code[truth]] == 0)
    return {k: v for k, v in masks.items() if v.any()}


def decision_limits(sig, truth, menu):
    """检验共同成功动作及第 89 项的三表条件实验。"""
    counts = {}
    for space, domain in (("universe", TABLES), ("observed", np.unique(truth))):
        rows = counts[space] = {}
        for name in ("one", "fixed_two", "fixed_all", "two", "all"):
            code = sig[name]
            common = np.full(code.max() + 1, 32767)
            np.bitwise_and.at(common, code[domain], domain)
            rows[name] = np.flatnonzero((truth > 0) & (common[code[truth]] == 0)).tolist()
    i = 89
    C = np.flatnonzero(sig["one"] == sig["one"][truth[i]])
    assert C.tolist() == [1026, 8208, 16392]
    assert np.array_equal(C, np.flatnonzero(sig["fixed_all"] == sig["fixed_all"][truth[i]]))
    assert np.all(REWARD[C].sum(axis=0) <= 1) and np.all(REWARD[C].sum(axis=1) == 2)
    assert np.intersect1d(C, truth).tolist() == [1026]
    # 记录所有信息性通道，按是否为一个候选或两个候选的混合进行检验。
    varying, tests = {}, [70, 58, 54]
    for m in menu:
        p = m["p"][C]
        if p.min() == p.max():
            continue
        inner = np.flatnonzero(p > 0)
        assert m["r"] == 2 and m["machine"] == 3 and len(inner) in (1, 2)
        assert np.all(p[inner] == 1 / (15 * len(inner)))
        varying[m["id"]] = p.tolist()
    assert np.array_equal([varying[j] for j in tests], np.eye(3) / 15)
    # 给定全零路径，枚举最优猜测后剩余两个候选的测试次数。
    q, n = 14 / 15, 120
    failure = min((q ** u + q ** v) / 3 for u in range(n + 1) for v in range(n - u + 1))
    assert abs(failure - 2 / 3 * q**60) < 1.e-14
    return dict(no_common_success_ids=counts, conditional=dict(
        task=i, candidates=C.tolist(), informative_probes=varying, direct_tests=tests,
        cost=2 * n, old_minimax=1 / 3, mixed_minimax=1 - failure))


def matching_cases(data, truth, sig, menu):
    """对所有恰好两个成功停用对且互不相交的任务，找出同签名的三种配对。"""
    physical = data["calibration"]["physical_pairs"]
    cases = []
    for i, f in enumerate(truth):
        if int(f).bit_count() != 2:
            continue
        e, g = [physical[j] for j in np.flatnonzero(REWARD[f])]
        if set(e) & set(g):
            continue
        swaps = [(e[1], b) for b in (e[1], *g)]
        C = []
        for u, v in swaps:
            ids = list(range(6))
            ids[u], ids[v] = ids[v], ids[u]
            C.append(sum(1 << physical.index(sorted(ids[j] for j in pair)) for pair in (e, g)))
        for name in ("one", "fixed_all"):
            assert sorted(C) == np.flatnonzero(sig[name] == sig[name][f]).tolist()
        assert np.all(REWARD[C].sum(axis=0) <= 1)
        direct = []
        for target in np.eye(3) / 15:
            direct.append(next(m["id"] for m in menu if m["machine"] == 3 and m["r"] == 2
                               and np.array_equal(m["p"][C], target)))
        for m in menu:
            p = m["p"][C]
            if np.ptp(p) != 0:
                assert m["r"] == 2 and m["machine"] == 3
                assert np.all(p[p > 0] == 1 / (15 * np.count_nonzero(p)))
        cases.append(dict(task=i, ordinal=len(cases), candidates=C, direct_tests=direct, swaps=swaps))
    assert [r["task"] for r in cases] == [89, 643, 862, 905, 1946]
    return cases


def conditional_replay(data, menu, old, controllers, case):
    """实际交换同一批训练分片，逐流跑32步工具与末端分类。"""
    candidates, tests = case["candidates"], np.array(case["direct_tests"])
    X, y, _, training, test = BASE["split_digits"]()
    fold, batch = divmod(case["task"], 194)
    ids = test[4 * batch:4 * batch + 4]
    T, physical = (data["calibration"][k] for k in ("transitions", "physical_pairs"))
    physical = [tuple(pair) for pair in physical]
    actions = np.array([np.flatnonzero(REWARD[f])[0] for f in candidates])
    old_pairs = [m["id"] for m in menu if m["machine"] == old and m["r"] == 2]
    assert all(np.ptp(menu[a]["p"][candidates]) == 0 for a in old_pairs)
    seeds = [3371, 3372, 3373, 3374]
    reps = 100
    outcomes = []
    for t, swap in enumerate(case["swaps"]):
        order = np.arange(6)
        u, v = swap
        order[u], order[v] = v, u
        centers = X[training[order, :, fold]]
        audited = BASE["audit"](centers, 1, physical, T, X[ids], y[ids], 5090 + t)
        f = int(audited.all(axis=0) @ BITS)
        assert f == candidates[t]
        query = BASE["make_terminal"](centers, 1, physical, controllers)(X[ids], y[ids])
        for seed in seeds:
            for default in range(3):
                rng = np.random.default_rng([seed, t, default, case["ordinal"]])
                measured = np.delete(np.arange(3), default)
                hits = query(np.tile(tests[measured], reps), 60, 2, rng).reshape(-1, 2)
                assert np.all(hits[:, measured != t] == 0)
                choice = np.where(hits.any(axis=1), measured[hits.argmax(axis=1)], default)
                correct = int(REWARD[f, actions[choice]].sum())
                # 所有旧机探针在三表上的似然相同，因此后验恒为均匀分布。
                # 按同一预算轮换旧机双探针。并列动作使用均匀抽签的精确期望。
                old_ids = np.resize(old_pairs, 2 * reps)
                ref = query(old_ids, 60, 2, rng)
                ref_p = np.array([menu[a]["p"][candidates] for a in old_ids])
                ref_ll = xlogy(ref[:, None], ref_p) + xlogy(60 - ref[:, None], 1 - ref_p)
                assert np.isfinite(ref_ll).all() and np.all(np.ptp(ref_ll, axis=1) == 0)
                outcomes.append(dict(truth=f, order=order.tolist(), seed=seed, default=default,
                                     trials=reps, mixed_correct=correct, mixed_hits=hits.sum(axis=0).tolist(),
                                     old_hits=int(ref.sum()), old_expected_hit=float(REWARD[f, actions].mean())))
    N = len(outcomes) * reps
    return dict(**case, test_ids=ids.tolist(), seeds=seeds, trials=N,
                calls_per_policy=N * 240, old_expected_hit=1 / 3,
                mixed_hit=sum(row["mixed_correct"] for row in outcomes) / N, rows=outcomes)


def summarize(outcomes, trace, masks):
    summaries = {}
    for k, mask in masks.items():
        g = summaries[k] = dict(tasks=int(mask.sum()))
        for name, arr in outcomes.items():
            subset = arr[:, mask, :]
            stats = g[name] = dict(hit=float(subset[:, :, 0].mean()),
                                   exact=float(subset[:, :, 1].mean()),
                                   per_seed=subset[:, :, 0].mean(axis=1).tolist(),
                                   posterior_regret=float(subset[:, :, 2].mean()))
            if k == "all":
                stats["per_fold"] = arr[:, :, 0].reshape(len(arr), 16, 194).mean(axis=(0, 2)).tolist()
            if name in trace:
                t = trace[name][:, mask]
                stats.update(machine3_tasks=int((t[..., 0] == 3).any(axis=2).sum()),
                             pair_blocks=int((t[..., 1] == 2).sum()),
                             zero_gain_blocks=int((t[..., 2] == 0).sum()),
                             max_omitted_mass=float(t[..., 3].max()))
        for other in ("balanced", "single", "fixed"):
            delta = outcomes["mixed"][:, mask, 0] - outcomes[other][:, mask, 0]
            g["mixed_minus_" + other] = dict(mean=float(delta.mean()),
                                              wins=int((delta > 0).sum()),
                                              losses=int((delta < 0).sum()),
                                              per_seed=delta.mean(axis=1).tolist())
    return summaries


def score(ll, f):
    actions, regret = final(ll)
    best = ll >= ll.max() - 1.e-9
    return evaluate(f, actions), float(best[f] / best.sum()), regret


def archive(design, data, truth):
    """给原来保存的逐次观测重新计算含全部似然的终端动作。"""
    results = {"pilot": [], "one": [], "fixed": [], "mixed": []}
    for f, log in zip(truth, data["logs"]):
        init = design.pilot(log["hits"], PILOT)
        large = design.pilot(np.add(log["hits"], log["extra"]), PILOT + EXTRA)
        for name, ll in (("pilot", init), ("one", large), ("fixed", init), ("mixed", init)):
            if name in ("pilot", "one"):
                assert np.flatnonzero(ll >= ll.max() - 1.e-9).tolist() == log["ties"][name]
            else:
                for a, h in log["trace"][name]:
                    ll = ll + BASE["cycle"]["loglike"](design.p[a], h, 10)
            results[name].append(score(ll, f)[0])
    return {k: dict(original=data["finite"]["all"][k]["choice_hit"],
                    full_posterior=float(np.mean(v)),
                    mean_cost=data["finite"]["all"][k]["mean_calls"]) for k, v in results.items()}


def experiment(design, truth, masks, seeds):
    modes = ("pilot", "balanced_ml", "balanced") + OPTIONS
    shape = (len(seeds), len(truth))
    results = {k: np.zeros(shape + (3,)) for k in modes}
    traces = {k: np.zeros(shape + (ROUNDS, 4)) for k in OPTIONS}
    misses = np.zeros(shape, bool)
    arm_counts = {k: Counter() for k in OPTIONS}
    examples = []
    for j, seed in enumerate(seeds):
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        public = design.p[np.ix_(design.single, truth)].T
        initial = rng.binomial(PILOT, public)
        extra = rng.binomial(EXTRA, public)
        uniforms = rng.random((len(truth), ROUNDS))
        for i, f in enumerate(truth):
            def observe(a, r):
                cdf = design.cdf[design.sizes[a]][design.counts[a, f]]
                return int(np.searchsorted(cdf, uniforms[i, r], side="right"))

            ll = design.pilot(initial[i], PILOT)
            assert np.isfinite(ll[f])
            misses[j, i] = ll[f] < ll.max() - 1.e-9
            results["pilot"][j, i] = score(ll, f)
            more = design.pilot(initial[i] + extra[i], PILOT + EXTRA)
            best = np.flatnonzero(more >= more.max() - 1.e-9)
            voted = best_mask(REWARD[best].sum(axis=0))
            y, exact, risk = score(more, f)
            results["balanced"][j, i] = y, exact, risk
            results["balanced_ml"][j, i] = evaluate(f, voted), exact, np.nan
            cache = {}
            for mode in OPTIONS:
                updated, trace = design.run(ll, mode, observe, cache)
                assert np.isfinite(updated[f])
                assert sum(design.arity[a] * design.n[a] for a, *_ in trace) == 240
                results[mode][j, i] = score(updated, f)
                for r, (a, h, gain, mass) in enumerate(trace):
                    arm_counts[mode][a] += 1
                    traces[mode][j, i, r] = (design.machine[a], design.arity[a], gain, mass)
            if len(examples) < 6 and results["mixed"][j, i, 0] > results["fixed"][j, i, 0]:
                examples.append(dict(task=i, seed=seed, truth=int(f), hits=initial[i].tolist(),
                                     mixed=trace, actions_mask=final(updated)[0],
                                     success={k: float(results[k][j, i, 0]) for k in modes}))
        print(seed, round(time.perf_counter() - start, 1),
              {k: round(float(v[j, :, 0].mean()), 6) for k, v in results.items()}, flush=True)
    summary = summarize(results, traces, masks)
    for g in summary.values():
        del g["balanced_ml"]["posterior_regret"]
    recovery = {k: dict(recovered_in_map=int((v[misses, 1] > 0).sum()),
                        recovered_unique=int((v[misses, 1] == 1).sum()),
                        hit=float(v[misses, 0].mean())) for k, v in results.items()}
    recovery.update(missed_initially=int(misses.sum()))
    return dict(summary=summary, recovery=recovery, arm_counts=arm_counts, examples=examples)


def main():
    data, truth, sig, menu, old, controllers = read_experiment()
    design = Design(sig, menu, old)
    masks = groups(sig, truth)
    print("groups", {k: int(v.sum()) for k, v in masks.items()}, flush=True)
    checks = [design.validate(design.pilot(data["logs"][i]["hits"], PILOT))
              for i in (1, 94, 731)]
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  seeds=SEEDS, pilot=PILOT, rounds=ROUNDS, per_round=COST, planning_cutoff=PLAN_DROP,
                  probes={k: design.arms[v].tolist() for k, v in design.pools.items()},
                  oracle=float(np.mean(truth > 0)), checks=checks, archive=archive(design, data, truth),
                  decision_limits=decision_limits(sig, truth, menu))
    report["conditional_replay"] = [conditional_replay(data, menu, old, controllers, case)
                                    for case in matching_cases(data, truth, sig, menu)]
    print("checks", checks, "archive", report["archive"], flush=True)
    report.update(experiment(design, truth, masks, SEEDS))
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
