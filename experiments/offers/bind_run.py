"""Run exactly one stage. Test uses the saved program and checks its provenance."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
import sys
from uuid import uuid4

from .prepare import HERE, UPSTREAM

from .run import WORK, WORKERS
from .score import OUT

TRAIN = range(431000,431512)
TEST = range(441000,442024)
CACHE = WORK / "reference-bound"


def worker():
    global engine
    os.chdir(WORK)
    from .binding import build
    engine = build()


def batch(args):
    from .binding import train_one, test_one
    index, meta = args
    rules = meta["rules"]
    rows = [train_one(engine,i) if rules is None else test_one(engine,i,rules)
            for i in range(index,index+16)]
    path = CACHE / f"{index}.json"
    temp = path.with_suffix(".part")
    temp.write_bytes(json.dumps(dict(meta=meta,rows=rows),sort_keys=True).encode())
    temp.replace(path)
    return index, sha256(path.read_bytes()).hexdigest()


def signature(seeds, rules):
    files = ["bind_run.py","binding.py","reference.py","session.py","fit.py",
             "identity.py","run.py","prepare.py","upstream.json"]
    return dict(revision=UPSTREAM["revision"],start=seeds.start,stop=seeds.stop,rules=rules,
                sources={k:sha256((HERE/k).read_bytes()).hexdigest() for k in files})


def read(seeds,rules=None):
    stamp = CACHE/f"complete-{seeds.start}.json"
    manifest = json.loads(stamp.read_bytes())
    meta = dict(signature(seeds,rules),run=manifest["run"])
    result = []
    for i in seeds[::16]:
        data = (CACHE/f"{i}.json").read_bytes()
        if manifest["hashes"].get(str(i)) != sha256(data).hexdigest():
            raise ValueError(f"incomplete batch {i}")
        batch = json.loads(data)
        if batch["meta"] != meta:
            raise ValueError(f"stale code, run or policies at {i}")
        result.extend(batch["rows"])
    if [r["seed"] for r in result] != list(seeds):
        raise ValueError("seed sequence changed")
    return result


def execute(seeds,rules=None):
    run = uuid4().hex
    meta = dict(signature(seeds,rules),run=run)
    hashes = {}
    stamp = CACHE/f"complete-{seeds.start}.json"
    stamp.unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=worker) as pool:
        args = [(i,meta) for i in seeds[::16]]
        for j,(i,digest) in enumerate(pool.map(batch,args),1):
            hashes[i] = digest
            if j%8 == 0:
                print("completed",i,j,len(args),flush=True)
    stamp.write_text(json.dumps(dict(run=run,hashes=hashes)),encoding="utf8")


def dump(name,data):
    path = OUT/name
    payload = json.dumps(data,sort_keys=True,indent=2)+"\n"
    path.write_bytes(payload.encode())
    print(name,sha256(payload.encode()).hexdigest())


def main(stage):
    if not __debug__:
        raise ValueError("integrity checks require non-optimized Python")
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
    if json.loads((OUT/"fit.json").read_text(encoding="utf8")) != fitted:
        raise ValueError("cached training results disagree with the frozen policies")
    if stage=="test":
        execute(TEST,fitted["policies"])
    else:
        assert stage=="report"
    from .bind_score import report
    result = report(train,read(TEST,fitted["policies"]),fitted["policies"])
    print(result["primary"])
    dump("binding.json",result)


if __name__=="__main__":
    main(sys.argv[1])
