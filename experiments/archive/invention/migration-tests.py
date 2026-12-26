"""三角色封档实验。仅需 Python 3.10+ 标准库，脚本、真值表、无向划分分开计数。"""
from collections import Counter, deque
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
import json
import math


ROOT = Path(__file__).resolve().parent
LETTERS = (0, 1, 2)
ALPHABET = LETTERS + (-1,)
MASKS = tuple(range(8))
PORTS = tuple(product(range(1, 8), repeat=2))
EDITS = (1, 2, 4)
LIMITS = tuple(range(3, 11))
PRICES = (0, 1, 2, 3, 4, 5, 6, 10, 100)
N_HIST = 24
HIST_LEN = 512


def replay(word, s, b, v, mode="normal", change=0):
    x = y = 0
    if mode == "saturate":
        for a in word:
            x = 0 if a == -1 else min(2, x + 1)
        return int(x == 2)
    for t, a in enumerate(word):
        if change and t == len(word) // 2:
            s ^= change
        if a == -1:
            x = 0
            if mode == "clear_both":
                y = 0
        else:
            y ^= ((v >> a) & 1) * x
            x = (((s >> a) & 1) * x) ^ ((b >> a) & 1)
    return y


def cube(f):
    return tuple(s for s in MASKS if f >> s & 1)


def expand(group):
    return tuple(sorted({s ^ d for s in group for d in (0,) + EDITS}))


def geometry(f):
    cells = [cube(f), cube(255 ^ f)]
    sizes = [len(c) for c in cells]
    neighborhoods = [expand(c) for c in cells]
    distances = [[(i ^ j).bit_count() for i in c for j in c] for c in cells]
    return dict(n=max(sizes), r=max(map(len, neighborhoods)), cells=cells,
                diameter=max(max(d, default=0) for d in distances),
                mean=max(Fraction(sum(d), len(d) or 1) for d in distances),
                mass=max(map(sum, distances)))


GEO = {f: geometry(f) for f in range(256)}
BALANCED = [f for f in GEO if GEO[f]["n"] == 4]


def successor(state, b, v):
    x, y = state
    for a, z in enumerate((170, 204, 240)):
        xx = (x & z) ^ (255 if b >> a & 1 else 0)
        yield xx, y ^ (x if v >> a & 1 else 0)
    yield 0, y


def enumerate_programs(b, v):
    # 广搜在联合状态上去重，计数动态规划则保留到同一状态的每一条字面路径。
    start = (0, 0)
    paths = {start: ()}
    queue = deque([start])
    words = {}
    trans = {}
    while queue:
        state = queue.popleft()
        words.setdefault(state[1], paths[state])
        trans[state] = tuple(successor(state, b, v))
        for a, dest in zip(ALPHABET, trans[state]):
            if dest not in paths:
                paths[dest] = paths[state] + (a,)
                queue.append(dest)
    assert len(words) == 256
    for f, word in words.items():
        assert f == sum(replay(word, s, b, v) << s for s in MASKS)
    counts, cumulative, layer = {}, Counter(), Counter({start: 1})
    for steps in range(max(LIMITS) + 1):
        for (_, y), mult in layer.items():
            cumulative[y] += mult
        assert sum(cumulative.values()) == (4 ** (steps + 1) - 1) // 3
        if steps in LIMITS:
            assert set(cumulative) == {f for f, w in words.items() if len(w) <= steps}
            counts[steps] = cumulative.copy()
        if steps < max(LIMITS):
            nxt = Counter()
            for st, mult in layer.items():
                for dest in trans[st]:
                    nxt[dest] += mult
            layer = nxt
    return words, counts, len(paths)


def seal(word, masks):
    # 一个掩码占九位，按掩码、读端口、写端口顺序拼接，最后整体补零至整字节。
    data = 0
    for idx, s in enumerate(masks):
        x = mat = 0
        for a in word:
            if a < 0:
                x = 0
            else:
                mat ^= x << (3 * a)
                x = (x if s >> a & 1 else 0) ^ (1 << a)
        data |= mat << (idx * 9)
    return data.to_bytes((9 * len(masks) + 7) // 8, "little")


def decode(blob, masks, s, b, v):
    mat = (int.from_bytes(blob, "little") >> (9 * masks.index(s))) & 511
    rows = sum(b << (3 * i) for i in LETTERS if v >> i & 1)
    return (mat & rows).bit_count() % 2


def coordinate_cells(q):
    return [tuple(s for s in MASKS if s % (1 << q) == i) for i in range(1 << q)]


def check_seals(histories):
    subsets = {expand(c) for f in BALANCED for c in GEO[f]["cells"]}
    subsets.update(expand(c) for q in range(4) for c in coordinate_cells(q))
    lengths, checks, decoded = {}, 0, []
    for word in histories:
        truth = {(s, b, v): replay(word, s, b, v) for s, b, v in product(MASKS, repeat=3)}
        stored = {}
        for masks in sorted(subsets):
            blob = seal(word, masks)
            assert len(blob) == lengths.setdefault(len(masks), len(blob))
            for s, b, v in product(masks, MASKS, MASKS):
                got = decode(blob, masks, s, b, v)
                assert got == truth[s, b, v]
                checks += 1
                if len(masks) == 4:
                    stored[s, b, v] = got
        assert stored == truth
        decoded.append(stored)
    return dict(histories=len(histories), events_each=HIST_LEN, packed_raw_bytes=HIST_LEN // 4,
                distinct_envelopes=len(subsets), bytes_by_r=lengths, comparisons=checks,
                mismatches=0), decoded


def hist(values):
    return dict(sorted(Counter(values).items()))


def mean(values):
    return sum(values) / len(values)


def script_sweep(sizes):
    assert len(BALANCED) == 70
    assert {GEO[f]["r"] for f in BALANCED} == {7, 8}
    assert sum(GEO[f]["r"] == 7 for f in BALANCED) == 8
    for f in BALANCED:
        assert all(len(expand(c)) == GEO[f]["r"] for c in GEO[f]["cells"])
    # 与已存的基准表只作结果比对，不使用其脚本或隐藏参数进行选择。
    prior = {(r["b"], r["v"]): r for r in json.loads(
        (ROOT / "upgrade-search.json").read_text(encoding="utf8"))}
    details, aggregate = [], {l: [] for l in LIMITS}
    for b, v in PORTS:
        words, counts, nstates = enumerate_programs(b, v)
        assert nstates == prior[b, v]["automaton_states"]
        i, j = next((i, j) for i, j in product(LETTERS, repeat=2)
                    if replay((i, j), 0, b, v))
        for s, k in product(MASKS, LETTERS):
            assert (replay((i, k, j), s, b, v) ^ ((b ^ v) >> k & 1)) == (s >> k & 1)
        ties = []
        for f in BALANCED:
            ties.append([f, words[f], GEO[f]["r"], [counts[l][f] for l in LIMITS]])
        selected = {}
        for l in LIMITS:
            feasible = counts[l]
            optimal_n = min(GEO[f]["n"] for f in feasible)
            balanced = [f for f in feasible if GEO[f]["n"] == optimal_n]
            assert optimal_n == 4
            def pick(key):
                return min(feasible, key=lambda f: (GEO[f][key], GEO[f]["n"], len(words[f]), f))
            winners = {key: pick(key) for key in ("n", "diameter", "mean", "mass", "r")}
            selected[l] = winners
            if l == 10:
                for key, field in (("n", "cheap"), ("r", "full")):
                    assert winners[key] == prior[b, v][field]["value"]
            compact = [f for f in balanced if GEO[f]["r"] == 7]
            def partitions(tables):
                return {min(f, f ^ 255) for f in tables}
            wtot = sum(feasible[f] for f in balanced)
            wgood = sum(feasible[f] for f in compact)
            row = dict(b=b, v=v, n_tables=len(balanced), n_scripts=wtot,
                       n_compact=len(compact), achievable=bool(compact),
                       p_table=Fraction(len(compact), len(balanced)),
                       p_word=Fraction(wgood, wtot),
                       p_partition=Fraction(len(partitions(compact)), len(partitions(balanced))),
                       steps_table=Fraction(sum(len(words[f]) for f in balanced), len(balanced)))
            for key, f in winners.items():
                row[key] = (GEO[f]["r"], len(words[f]))
                tied = [g for g in feasible if (GEO[g][key], GEO[g]["n"]) ==
                        (GEO[f][key], GEO[f]["n"])]
                row["uniform_" + key] = Fraction(sum(GEO[g]["r"] == 7 for g in tied), len(tied))
            assert row["uniform_n"] == row["p_table"]
            aggregate[l].append(row)
        details.append(dict(b=b, v=v, states=nstates, balanced=ties, selected=selected))

    summary, pricing = [], []
    for l, rows in aggregate.items():
        item = dict(limit=l, feasible_volume_tables=hist(r["n_tables"] for r in rows),
                    compact_tables=hist(r["n_compact"] for r in rows),
                    feasible_volume_words=hist(r["n_scripts"] for r in rows),
                    compact_available=sum(r["achievable"] for r in rows),
                    mean_table_steps=float(mean([r["steps_table"] for r in rows])))
        for key in ("p_table", "p_word", "p_partition"):
            p = mean([r[key] for r in rows])
            item[key] = dict(probability=float(p), fraction=str(p), expected_bytes=float(9 - p))
        for key in ("n", "diameter", "mean", "mass", "r"):
            item[key] = dict(r=hist(row[key][0] for row in rows),
                             steps=hist(row[key][1] for row in rows),
                             uniform_p7=float(mean([row["uniform_" + key] for row in rows])),
                             mean_bytes=mean([sizes[row[key][0]] for row in rows]))
        summary.append(item)
        for c in PRICES:
            budget = l + c
            q = min(3, budget // (3 + c))
            coord = max(len(expand(cell)) for cell in coordinate_cells(q))
            assert coord == (1 + q) * (1 << (3 - q))
            costs = [row["r"][0] - coord for row in rows]
            pricing.append(dict(limit=l, price=c, budget=budget, q=q, coordinate_r=coord,
                                coordinate_bytes=sizes[coord], one_better=sum(d < 0 for d in costs),
                                tie=costs.count(0), coordinate_better=sum(d > 0 for d in costs)))
    return dict(limits=LIMITS, ports=len(PORTS), universe=hist(GEO[f]["r"] for f in BALANCED),
                sweep=summary, equal_budget=pricing, details=details)


def make_probes():
    rng = Random(8211)
    fresh = tuple(tuple(rng.choice(ALPHABET) for _ in range(n)) for n in range(5, 13))
    base = ((),) + tuple((a,) for a in LETTERS) + tuple(product(LETTERS, repeat=2))
    probes = {}
    for i, j in product(LETTERS, repeat=2):
        coords = tuple((i, k, j) for k in LETTERS)
        diagnose = ((i, j, -1), (i, j, i, j)) + tuple(w + (-1,) for w in coords)
        scripts = base + coords + fresh + diagnose
        assert len(set(scripts)) == len(scripts) == 29
        probes[i, j] = scripts
    return probes


PROBES = make_probes()
STAGES = (16, 24, 29)
WORLDS = tuple((s, b, v) for s in MASKS for b, v in PORTS)


def anchor(b, v):
    return (b & -b).bit_length() - 1, (v & -v).bit_length() - 1


def signature(s, b, v, ij, mode="normal", drift=0):
    return sum(replay(w, s if k < 16 else s ^ drift, b, v, mode) << k
               for k, w in enumerate(PROBES[ij]))


def fit(bits):
    # 接收器只能使用空串、单步和两步的观测来选择锚点，再由三个三步脚本求 s。
    if bits & 15:
        return None
    J = (bits >> 4) & 511
    if not J:
        return None
    i, j = divmod((J & -J).bit_length() - 1, 3)
    b = sum(((J >> (a * 3 + j)) & 1) << a for a in LETTERS)
    v = (J >> (i * 3)) & 7
    if J != sum(v << (a * 3) for a in LETTERS if b >> a & 1):
        return None
    return ((bits >> 13) & 7) ^ b ^ v, b, v


CODES = {(s, b, v): signature(s, b, v, anchor(b, v)) for s, b, v in WORLDS}


def loss_tables(histories, decoded):
    # 回放只归验证器。预测从已封装且已解码的九位响应矩阵取得，任务端口后揭晓。
    # 一个样本 = 一条历史、一组未来非零端口、一个指定的单点修改。
    def vector(bank, mask):
        return sum(bank[mask, b, v] << pos for pos, (b, v) in enumerate(PORTS))
    model = [tuple(vector(bank, s) for s in MASKS) for bank in decoded]
    def outcomes(kind, change):
        if kind == "normal":
            return model
        return [tuple(sum(replay(w, s, b, v, kind, change) << pos
                          for pos, (b, v) in enumerate(PORTS)) for s in MASKS) for w in histories]
    records = {}
    for mode, change in (("normal", 0), ("clear_both", 0), *(("midstream", d) for d in EDITS)):
        truth = outcomes(mode, change)
        for s, fitted in product(MASKS, repeat=2):
            counts = Counter()
            available = expand((fitted,))
            for reference, predicted in zip(truth, model):
                a, ahat = reference[s], predicted[fitted]
                counts["actual"] += (a ^ ahat).bit_count() * 3
                for d in EDITS:
                    t, that = reference[s ^ d], predicted[fitted ^ d]
                    counts["repair"] += (t ^ that).bit_count()
                    counts["xor"] += (a ^ t ^ ahat ^ that).bit_count()
                    # 两个带符号差不同，恰在异或位不同或二者均翻转但方向相反时。
                    counts["signed"] += ((a ^ t ^ ahat ^ that) | ((a ^ t) & (a ^ ahat))).bit_count()
                    if s not in available or s ^ d not in available:
                        counts["missing"] += len(PORTS)
                    else:
                        counts["late_repair_wrong_joint"] += (t ^ predicted[s ^ d]).bit_count()
            den = len(histories) * len(PORTS) * 3
            keys = ("actual", "repair", "xor", "signed", "missing", "late_repair_wrong_joint")
            records[mode, change, s, fitted] = {key: counts[key] / den for key in keys}
    return records


def risk(records, weights):
    total = sum(weights.values())
    if not total:
        return None
    names = next(iter(records.values()))
    out = {metric: sum(p * records[key][metric] for key, p in weights.items()) / total
           for metric in names}
    joint = out.pop("late_repair_wrong_joint")
    out["late_repair_given_covered"] = (joint / (1 - out["missing"])
                                         if out["missing"] < 1 else None)
    return out


def misspecification(records, histories):
    cases = []
    for name in ("clean", "clear_both", "drift_at_test", "drift_after_test", "midstream", "saturate"):
        changes = EDITS if name.startswith("drift") or name == "midstream" else (0,)
        labels = WORLDS if name != "saturate" else ((7, 7, 7),)
        accepted = {n: Counter() for n in STAGES}
        all_models = Counter()
        first_fail = Counter()
        for (s, b, v), d in product(labels, changes):
            mode = name if name in ("clear_both", "saturate") else "normal"
            # 先跑共享前缀，仅按已见的两步矩阵决定后续脚本。
            prefix = sum(replay(w, s, b, v, mode) << k
                         for k, w in enumerate(PROBES[0, 0][:13]))
            _, ub, uv = fit(prefix)
            ij = anchor(ub, uv)
            obs = prefix | sum(replay(w, s ^ d if k >= 16 and name == "drift_at_test" else s,
                                      b, v, mode) << k for k, w in enumerate(PROBES[ij][13:], 13))
            estimate = fit(obs)
            assert estimate == (s, b, v)
            failure = obs ^ CODES[estimate]
            first_fail[(failure & -failure).bit_length() if failure else 0] += 1
            active_s = s ^ d if name.startswith("drift") else s
            key = (("midstream", d, s, s) if name == "midstream"
                   else (mode, 0, active_s, estimate[0]))
            all_models[key] += 1
            for n in STAGES:
                if not (failure & ((1 << n) - 1)):
                    accepted[n][key] += 1
        num = sum(all_models.values())
        if name == "saturate":
            forced = dict(actual=mean([replay(w, 7, 7, 7) != replay(w, 7, 7, 7, "saturate")
                                       for w in histories]))
        else:
            forced = risk(records, all_models)
        rows = []
        for n, weights in accepted.items():
            ok = sum(weights.values())
            err = (forced if ok else None) if name == "saturate" else risk(records, weights)
            rows.append(dict(probes=n, accepted=ok, acceptance=ok / num, errors_given_accept=err))
        cases.append(dict(name=name, worlds=num, first_failure_1based=dict(first_fail),
                          errors_if_no_checks=forced, stages=rows))
    return cases


def noise_sweep(records):
    # 不用蒙特卡罗。给定真模型和任一通过的拟合模型，后者唯一指定完整回答串。
    # 为正确处理自适应测量，真模型的响应按本条回答串所选择的锚点重新计算。
    assert all(fit(code) == h for h, code in CODES.items())
    assert len({code & 65535 for code in CODES.values()}) == len(WORLDS)
    assert sum(fit(pattern) is not None for pattern in range(65536)) == len(WORLDS)
    spectra = {n: Counter() for n in STAGES}
    for s, b, v in WORLDS:
        actual = {ij: signature(s, b, v, ij) for ij in PROBES}
        for (f, u, w), code in CODES.items():
            diff = actual[anchor(u, w)] ^ code
            for n in STAGES:
                distance = (diff & ((1 << n) - 1)).bit_count()
                spectra[n][s, f, (b, v) != (u, w), distance] += 1
    results = []
    for n, spectrum in spectra.items():
        assert sum(spectrum.values()) == len(WORLDS) ** 2
        for p in (0, 0.01, 0.05, 0.10):
            for repeats in ((1,) if not p else (1, 3, 5)):
                flip = sum(math.comb(repeats, k) * p ** k * (1 - p) ** (repeats - k)
                           for k in range(repeats // 2 + 1, repeats + 1))
                weights = Counter()
                wrong = wrong_mask = 0.0
                for (s, f, ports_wrong, d), count in spectrum.items():
                    prob = count * flip ** d * (1 - flip) ** (n - d) / len(WORLDS)
                    weights["normal", 0, s, f] += prob
                    if s != f or ports_wrong:
                        wrong += prob
                    if s != f:
                        wrong_mask += prob
                rate = sum(weights.values())
                assert math.isclose(rate - wrong, (1 - flip) ** n, abs_tol=1e-10)
                if not p:
                    assert math.isclose(rate, 1.0) and not wrong
                results.append(dict(probes=n, p=p, repeats=repeats, effective_flip=flip,
                                    terminals=n * repeats, events=sum(map(len, PROBES[0, 0][:n])) * repeats,
                                    reject=max(0., 1 - rate), wrong_accept=wrong,
                                    wrong_mask_accept=wrong_mask, wrong_given_accept=wrong / rate,
                                    errors_given_accept=risk(records, weights)))
    return results


def experiments():
    rng = Random(11777)
    histories = [tuple(rng.choice(ALPHABET) for _ in range(HIST_LEN)) for _ in range(N_HIST)]
    archive, decoded = check_seals(histories)
    selection = script_sweep(archive["bytes_by_r"])
    records = loss_tables(histories, decoded)
    ood = misspecification(records, histories)
    noise = noise_sweep(records)
    assert [x["stages"][-1]["accepted"] for x in ood] == [392, 0, 0, 1176, 1176, 0]
    assert not any(ood[0]["errors_if_no_checks"].values())
    tests = dict(history_seed=11777, probe_seed=8211, random_probes=PROBES[0, 0][16:24],
                 fit_worlds=len(WORLDS), per_world_repairs=N_HIST * len(PORTS) * 3,
                 divergence=ood, feedback=noise)
    return dict(archive=archive, selection=selection, checks=tests)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("校验依赖 assert，请勿启用 -O")
    results = experiments()
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")) + "\n", encoding="utf8")
    print(results["archive"])
    for row in results["selection"]["sweep"]:
        print(row["limit"], row["compact_available"],
              *(round(row[k]["probability"], 7) for k in ("p_table", "p_partition", "p_word")),
              *(round(row[k]["uniform_p7"], 7) for k in ("diameter", "mean", "mass")))
    for case in results["checks"]["divergence"]:
        print(case["name"], [r["accepted"] for r in case["stages"]], case["errors_if_no_checks"])
    print(output.name)
