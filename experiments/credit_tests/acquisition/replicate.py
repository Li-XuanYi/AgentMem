"""Independent seeds. No adaptive extension and no refitting after evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from . import analyze, study

METHODS = ("r2", "kg", "ucb", "ts", "local")
SEEDS = tuple(range(1000, 1256))
RAW = Path(".aris/r36/new_seeds.json")


def compute():
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = []
        for row in pool.map(study.job, [(s, True, True, METHODS) for s in SEEDS]):
            runs.append(row)
            if len(runs) % 32 == 0:
                print("replicates", len(runs), "elapsed", round(time.perf_counter()-start), flush=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(runs, separators=(",", ":")), encoding="utf8")


def aggregate():
    data = json.loads(RAW.read_bytes())
    if tuple(r["seed"] for r in data) != SEEDS or not all(r["active"] and r["permuted"] for r in data):
        raise ValueError("Wrong cohort")
    report = analyze.report([r["methods"] for r in data], METHODS)
    best = 0.
    for i, entry in enumerate(sorted(report["paired"].values(), key=lambda v: v["p"])):
        best = max(best, min(1., (len(METHODS) - 1 - i) * entry["p"]))
        entry["holm"] = best
    (study.HERE / "replication.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["paired"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--aggregate-only", action="store_true")
    if not cli.parse_args().aggregate_only:
        compute()
    aggregate()
