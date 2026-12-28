"""Construct candidate sets and query-local features without target annotations."""
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.delivery_credit import inputs, pool, run
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from . import bridge

ROOT = Path(".aris/exchange39")
HERE = Path(__file__).parent
REAL = [(0, 1, 2, 4), (0, 1, 2, 3)]
KEEP = np.array(REAL + [c for c in combinations(range(8), 4) if c not in REAL])
OPTIONS = np.array([[x for x in range(12) if x not in row] for row in KEEP])
MENU = np.concatenate([KEEP[:, None, :].repeat(8, axis=1), OPTIONS[:, :, None]], axis=2)
UNIQUE = {tuple(sorted(x)) for x in MENU.reshape(-1, 5)}


def targets(gold):
    """Rows are probes. Outside-12 evidence cannot be repaired in any row."""
    required = np.zeros(12, bool)
    outside = False
    for i in gold:
        if i < 0 or i >= 12:
            outside = True
        else:
            required[i] = True
    if not gold:
        raise ValueError("need nonempty support")
    in_r = (required[KEEP].sum(axis=1) == required.sum()) & (not outside)
    success = (required[MENU].sum(axis=2) == required.sum()) & (not outside)
    count = success.sum(axis=1)
    if not np.all((count == 0) | (count == 1) | (count == 8)) or not np.array_equal(in_r, count == 8):
        raise ValueError("unexpected coverage responses")
    winner = np.where(count == 1, success.argmax(axis=1), 8)
    return winner, in_r, required[OPTIONS]


def features(ids, z, data, words, training):
    """Each row chooses a shared final position. No slot or rank feature."""
    core, opts = (KEEP, OPTIONS) if training else (KEEP[:2], OPTIONS[:2])
    basic, groups, sim, _ = data
    base = z[opts]/2
    # Use only the six item properties. Ignore rank and old neighborhood channels.
    static = basic[opts, :6]
    same = groups[opts, None] == groups[core][:, None]
    near = np.abs(ids[opts, None] - ids[core][:, None]) == 1

    def pairs(a):
        return a[opts[:, :, None], core[:, None, :]]

    sem = pairs(sim)
    link = pairs(words["link"])
    control = pairs(words["control"])
    remaining = ~words["qhit"][core].any(axis=1)
    weights = words["idf"]
    if weights.sum():
        weights = weights / weights.sum()
    mass = remaining * weights
    exclusive = (words["qhit"][opts] * mass[:, None, :]).sum(axis=2)
    dynamic = np.stack((sem.max(axis=2), sem.mean(axis=2), same.any(axis=2),
                        (same & near).any(axis=2), near.any(axis=2), exclusive,
                        link.max(axis=2), (link - control).max(axis=2),
                        (link - pairs(words["random_control"])).max(axis=2),
                        (pairs(words["shuffle"]) - control).max(axis=2),
                        link.mean(axis=2)), axis=2)
    scaled = basic[:, 0]
    a = scaled[core]
    top = np.sort(scaled[opts], axis=1)
    context = np.column_stack((np.ones(len(core)), a.mean(axis=1), np.ptp(a, axis=1),
                               top[:, -1], top[:, -1]-top[:, -2], mass.sum(axis=1)))
    return np.concatenate((static, dynamic), axis=2), base, context


def caches():
    # Use only encoder, pooling and score caches, never previous target predictions.
    root = inputs.ROOT
    run.verify("fit")
    packets, lookup = pool.inputs()
    pools = read(root/"pool.json", read(root/"pool_stats.json")["digest"])
    meta = read(root/"cross_stats.json")
    if checksum(root/"cross.npy") != meta["digest"]:
        raise ValueError("unexpected reranker logits")
    logits = np.load(root/"cross.npy", allow_pickle=False)
    cursor = 0
    for name, groups in packets.items():
        items = []
        for (_, group, q, packet), row in zip(inputs.queries({name: groups}), pools[name], strict=True):
            pred = logits[cursor:cursor+50]
            cursor += 50
            ids, data = run.features(packet, row, pred, lookup)
            z = pred[np.argsort(-pred, kind="stable")].astype(float)
            words = bridge.build(packet["docs"], q, ids, z)
            design = features(ids, z, data, words, name == "train")
            items.append((*design, ids[:12], group, words["distance"]))
        if len(items)*50 != meta["pair_counts"][name]:
            raise ValueError("candidate pool length mismatch")
        yield name, {k: np.stack(v) for k, v in zip(
            ("x", "base", "context", "ids", "group", "dist"), zip(*items), strict=True)}
    if cursor != len(logits):
        raise ValueError("unused reranker logits")


def seal(stage, files):
    save(ROOT/(stage+".seal.json"), {p.as_posix(): checksum(p) for p in files})


def verify(stage):
    for name, digest in read(ROOT/(stage+".seal.json")).items():
        if checksum(Path(name)) != digest:
            raise ValueError(f"changed after {stage}: {name}")


def load(split):
    with np.load(ROOT/(split+".npz"), allow_pickle=False) as cache:
        return {k: cache[k] for k in cache}


def main():
    from time import perf_counter
    ROOT.mkdir(exist_ok=True, parents=True)
    files = [HERE/f for f in ("PLAN.md", "design.py", "bridge.py")]
    files += [inputs.ROOT/f for f in ("fit.seal.json", "encoding.json", "pool_stats.json", "cross_stats.json")]
    stats = {}
    start = perf_counter()
    for name, data in caches():
        path = ROOT/(name+".npz")
        np.savez(path, **data)
        files.append(path)
        d = data["dist"][:, :5, :]
        stats[name] = dict(questions=len(d), rows=len(d)*data["x"].shape[1],
                           match_mean=float(d.mean()), match_median=float(np.median(d)),
                           match_p90=float(np.quantile(d, .9)), match_max=float(d.max()),
                           seconds=perf_counter()-start)
        print(name, stats[name], flush=True)
        start = perf_counter()
    save(ROOT/"design.json", stats)
    seal("design", files+[ROOT/"design.json"])


if __name__ == "__main__":
    main()
