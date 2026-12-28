"""Run exactly one stage. Test uses the saved program and checks its provenance."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
import sys

from .run import WORK, WORKERS
from .score import OUT

TRAIN = range(431000,431512)
TEST = range(441000,442024)
CACHE = WORK / "reference"


def worker():
    global engine
    os.chdir(WORK)
    from .binding import build
    engine = build()


def batch(args):
    from .binding import train_one, test_one
    index, rules = args
    rows = [train_one(engine,i) if rules is None else test_one(engine,i,rules)
            for i in range(index,index+16)]
    path = CACHE / f"{index}.json"
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(rows,sort_keys=True),encoding="utf8")
    temp.replace(path)
    return index


def read(seeds):
    result = []
    for i in seeds[::16]:
        result.extend(json.loads((CACHE/f"{i}.json").read_text(encoding="utf8")))
    assert [r["seed"] for r in result] == list(seeds)
    return result


def execute(seeds,rules=None):
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=worker) as pool:
        args = [(i,rules) for i in seeds[::16]]
        for j,i in enumerate(pool.map(batch,args),1):
            if j%8 == 0:
                print("completed",i,j,len(args),flush=True)


def dump(name,data):
    path = OUT/name
    payload = json.dumps(data,sort_keys=True,indent=2)+"\n"
    path.write_bytes(payload.encode())
    print(name,sha256(payload.encode()).hexdigest())


def main(stage):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if stage=="train":
        execute(TRAIN)
    from .fit import fit
    train = read(TRAIN)
    fitted = fit(train)
    if stage in ("train","fit"):
        print(fitted["policies"],fitted["costs"])
        dump("fit.json",fitted)
        return
    assert json.loads((OUT/"fit.json").read_text(encoding="utf8")) == fitted
    if stage=="test":
        execute(TEST,fitted["policies"])
    else:
        assert stage=="report"
    from .bind_score import report
    result = report(train,read(TEST),fitted["policies"])
    print(result["primary"])
    dump("binding.json",result)


if __name__=="__main__":
    main(sys.argv[1])
