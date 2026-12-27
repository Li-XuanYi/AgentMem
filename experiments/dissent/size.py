"""Optional compression control; runtime zlib versions can differ."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path
import zlib

from . import bench
from .learner import Pool, pack_ints
from .revision import pending_pool


def compare(pool):
    grouped, expected = pool.snapshot()
    ordered = sorted((t, c) for c, group in pool.groups.items() for t in group)
    head = 4+int.from_bytes(grouped[:4], "little")
    head += (pool.slots*pool.n_actions.bit_length()+7)//8
    rows = pack_ints((s.pending << pool.n_actions | s.possible for _, s in ordered),
                     pool.slots+pool.n_actions)
    flat = grouped[:head]+rows
    if len(flat) != expected:
        raise ValueError("inconsistent flat size")
    return (len(grouped), len(flat), len(zlib.compress(grouped, 9)),
            len(zlib.compress(flat, 9)))


def run(root, out):
    predictions = json.loads((out/"predictions.json").read_bytes())["real_world"]
    voter = json.loads((out/"program.json").read_bytes())
    src = pending_pool(voter, bench.load(root, "real_world"),
                       {s: v["cells"] for s, v in predictions.items()})
    cal = bench.load(root, "calibration")
    pool = Pool(len(bench.ACTIONS), len(cal))
    for i, action in enumerate(bench.actions(root).values()):
        pool.start(i, action)
    costs = []
    for frame in zip_longest(*(bench.stream(row) for row in cal)):
        for i, terms in enumerate(frame):
            if terms is not None:
                pool.event(i, terms)
        costs.append(compare(pool))
    return dict(version=zlib.ZLIB_RUNTIME_VERSION, source=compare(src),
                calibration_max=list(map(max, zip(*costs))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))
