"""Run deterministic batches. Only aggregate and per-seed metrics are public."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

from .prepare import CHECKOUT, HERE

START, N = 421000, 1024
WORK = CHECKOUT.parent / "offers42"
CACHE = WORK / "corrected"
WORKERS = 6


def worker():
    global engine
    os.chdir(WORK)
    from .session import Engine
    engine = Engine()


def batch(index):
    from .session import case
    data = []
    for seed in range(index,index+16):
        _, goal, rows = case(engine,seed)
        data.append([seed,sha256(goal.encode()).hexdigest(),rows])
    out = CACHE / f"{index}.json"
    temp = out.with_suffix(".part")
    temp.write_text(json.dumps(data),encoding="utf8")
    temp.replace(out)
    return index


def main():
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    CACHE.mkdir(exist_ok=True,parents=True)
    batches = list(range(START,START+N,16))
    if batches:
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=worker) as pool:
            for j,start in enumerate(pool.map(batch,batches),1):
                print("completed",start,j,len(batches),flush=True)
    print("Batches complete. Run experiments.offers.score for tables.")


if __name__ == "__main__":
    main()
