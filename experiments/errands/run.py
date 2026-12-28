"""Run the two preregistered seed ranges. Local batches never enter the policy."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / ".aris" / "grid43" / "paired"
OUT = HERE / "results"
LEVELS = {"standard":("BabyAI-GoToSeq-v0",range(451000,453048)),
          "small":("BabyAI-GoToSeqS5R2-v0",range(454000,455024))}
WIDTH = 8


def signature():
    return {p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ("world.py","progress.py","run.py")}


def process(label,start,sig):
    from .world import setup, case
    rows = []
    env = setup(LEVELS[label][0])
    try:
        with open(os.devnull,"w") as sink, redirect_stdout(sink):
            for seed in range(start,start+WIDTH):
                try:
                    rows.append(case(env,seed))
                except Exception:
                    rows.append(dict(seed=seed,error=traceback.format_exc()))
    finally:
        env.close()
    path = WORK/f"{start}.json"
    tmp = path.with_suffix(".part")
    errors = [r["seed"] for r in rows if "error" in r]
    tmp.write_bytes(json.dumps(dict(signature=sig,rows=rows,errors=errors)).encode())
    tmp.replace(path)
    return errors


def load(label, start):
    raw = json.loads((WORK/f"{start}.json").read_bytes())
    if raw["signature"]!=signature() or raw["errors"]:
        raise ValueError(f"incompatible or failed batch {start} {raw['errors']}")
    if [r["seed"] for r in raw["rows"]]!=list(range(start,start+WIDTH)):
        raise ValueError("missing seed")
    if start not in LEVELS[label][1][::WIDTH]:
        raise ValueError(label)
    return raw["rows"]


def main():
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("enable assertions, set PYTHONHASHSEED=0")
    WORK.mkdir(exist_ok=True,parents=True)
    start_time = time.perf_counter()
    sig = signature()
    errors = []
    jobs = []
    for label,(_,seeds) in LEVELS.items():
        for seed in seeds[::WIDTH]:
            if "--resume" in sys.argv and (WORK/f"{seed}.json").exists():
                try:
                    load(label,seed)
                    continue
                except ValueError:
                    pass
            jobs.append((label,seed))
    workers = int(os.getenv("AGENTMEM_WORKERS","8"))
    print("batches",len(jobs),"workers",workers,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = [pool.submit(process,label,start,sig) for label,start in jobs]
        for j,f in enumerate(as_completed(items),1):
            err = f.result()
            errors.extend(err)
            if j%16 == 0 or j==len(jobs) or err:
                print(j,len(jobs),round(time.perf_counter()-start_time,1),
                      "errors",len(errors),err,flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    main()
