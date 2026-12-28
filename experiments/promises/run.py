"""Native GoToSeq paired comparisons. Re-run all batches for a fresh test."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
WORK = HERE.parents[1] / ".aris" / "promises45"
TEST = range(511000, 514072)
DEV = range(11000, 11128)
WIDTH = 8


def save(path, obj, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, sort_keys=True, indent=indent)+"\n").encode())


def worker(start, dev):
    from experiments.errands.world import setup
    from .simulation import trial
    env = setup("BabyAI-GoToSeq-v0")
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        rows = [trial(env, s, dev or s % 32 == 0) for s in range(start, start+WIDTH)]
    env.close()
    save(WORK / f"{start}.json", rows)


def load(span=TEST):
    rows = []
    for start in span[::WIDTH]:
        rows.extend(json.loads((WORK / f"{start}.json").read_bytes()))
    assert [r["seed"] for r in rows] == list(span)
    return rows


def main(dev):
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    span = DEV if dev else TEST
    start_time = time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        jobs = [pool.submit(worker, s, dev) for s in span[::WIDTH]]
        for i, f in enumerate(as_completed(jobs), 1):
            f.result()
            if i % 24 == 0 or i == len(jobs):
                print(i, len(jobs), round(time.monotonic() - start_time, 1), flush=True)


if __name__ == "__main__":
    main("--dev" in sys.argv)
