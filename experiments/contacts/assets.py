"""Fetch fixed public sources, check the earlier benchmark manifest and project columns."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from experiments.decision_memory.story import assets as previous

HERE = Path(__file__).resolve().parent
ROOT = Path(".aris/contacts56")
REPORTS = ROOT/"reports"
TRAIN = previous.DATA/"babilong-train-5k-samples/qa2/0k.json"
COHORTS = ("main2", "main3", "main7", "main8", "large2", "large3", "short7", "short8")


def read(path):
    return json.loads(path.read_bytes())


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"))+"\n", encoding="utf8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(fetch=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    old = read(previous.HERE/"manifest.json")
    for base, checks in ((previous.DATA, old["data"]), (previous.ROOT, old["sha256"])):
        for name, expected in checks.items():
            if digest(base/name) != expected:
                raise ValueError(name)
    sources = read(HERE/"sources.json")
    sources.update(read(HERE/"transfer_sources.json"))
    sources.update(read(HERE/"held_sources.json"))
    for name, spec in sources.items():
        path = ROOT/name
        if fetch and not path.exists():
            with urlopen("https://huggingface.co/datasets/RMT-team/"+spec["source"],
                         timeout=200) as response:
                raw = response.read()
            if sha256(raw).hexdigest() != spec["sha256"]:
                raise ValueError("source changed")
            with path.open("xb") as out:
                out.write(raw)
        if digest(path) != spec["sha256"]:
            raise ValueError(name)


def cohort(key, labels=False):
    task = int(key[-1])
    columns = ["target"] if labels else ["input", "question"]
    if key.startswith("large"):
        import pyarrow.parquet as pq
        rows = pq.read_table(ROOT/f"qa{task}.parquet", columns=columns).to_pylist()
    else:
        if key.startswith("short"):
            path = ROOT/f"qa{task}_0k.json"
        elif task in (2, 3):
            path = previous.DATA/f"babilong/qa{task}/16k.json"
        else:
            path = ROOT/f"qa{task}.json"
        rows = [{k: row[k] for k in columns} for row in read(path)]
    if len(rows) != (999 if key.startswith("large") else 100):
        raise ValueError("evaluation cohort")
    return rows


def references(key, rows):
    task = int(key[-1])
    paths = {}
    if key.startswith("large"):
        paths = {m: ROOT/f"{m}{task}.csv" for m in ("flash", "llama")}
    elif key == "main5":
        paths = {"gpt4": ROOT/"gpt5ref.csv", "mini": ROOT/"mini5.csv"}
    elif key.startswith("short"):
        paths["gpt4"] = ROOT/f"qa{task}_0k.csv"
    elif task in (2, 3):
        paths["gpt4"] = previous.ROOT/"evals"/previous.MODEL/f"qa{task}_16k_{previous.PROMPT}.csv"
        paths["mini"] = ROOT/f"mini{task}.csv"
    predictions = {}
    for m, path in paths.items():
        with path.open(encoding="utf8", newline="") as f:
            output = []
            for j, (r, example) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                if (int(r.get("index", r.get(""))) != j or
                        r["question"].strip() != example["question"].strip()):
                    raise ValueError("prediction misalignment")
                output.append(r["output"])
            predictions[m] = output
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-missing", action="store_true")
    verify(parser.parse_args().fetch_missing)
    print("all sources verified")
