"""Check the fixed BABILong reference assets, optionally fetching missing files."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
ROOT = Path(".aris/babi-baselines")
DATA = Path(".aris/babi-official")
MODEL = "openai/gpt-4-0125-preview"
PROMPT = "instruction_yes_examples_yes_post_prompt_yes"
COLUMNS = ["index", "question", "output"]


def sources(meta):
    base = "https://raw.githubusercontent.com/booydar/babilong/" + meta["code_revision"]
    for path in ("LICENSE", "babilong/__init__.py", "babilong/metrics.py",
                 "babilong/collect_results.py", "babilong/prompts.py",
                 "scripts/run_model_on_babilong.py"):
        yield "upstream/" + path, base + "/" + path
    base = ("https://huggingface.co/datasets/RMT-team/babilong_evals/resolve/"
            + meta["predictions_revision"])
    for task in ("qa2", "qa3"):
        for length in ("4k", "16k"):
            for ext in ("json", "csv"):
                path = f"{MODEL}/{task}_{length}_{PROMPT}.{ext}"
                yield "evals/" + path, base + "/" + path


def project_predictions(stream):
    import pandas as pd

    if stream.readline(120) != b",target,output,question\n":
        raise ValueError("Unexpected upstream CSV header")
    # Select only the source row index, model output and question in the CSV parser.
    table = pd.read_csv(
        stream, engine="c", header=None, usecols=[0, 2, 3],
        names=["index", "skip", "output", "question"],
        dtype={"index": "int64", "output": "str", "question": "str"},
        keep_default_na=False, na_filter=False,
    )
    return table[COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8")


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as stream:
                if url.endswith(".csv"):
                    return project_predictions(stream)
                return stream.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true",
                        help="Fetch missing assets only. CSV projection requires pandas 2.3.3.")
    args = parser.parse_args()
    meta = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for relative, digest in meta["data"].items():
        path = DATA / relative
        if not path.exists() and args.fetch_missing:
            name, task, length = relative.split("/")
            rev = meta["dataset_revision" if name == "babilong" else "train_revision"]
            url = f"https://huggingface.co/datasets/RMT-team/{name}/resolve/{rev}/data/{task}/{length}"
            data = fetch(url)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected data for {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid data for {relative}")
    files = dict(sources(meta))
    if set(files) != set(meta["sha256"]):
        raise ValueError("Manifest file list changed")
    rows = 0
    for relative, url in files.items():
        path = ROOT / relative
        if not path.exists() and args.fetch_missing:
            data = fetch(url)
            if sha256(data).hexdigest() != meta["sha256"][relative]:
                raise ValueError(f"Download checksum mismatch for {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
        if sha256(path.read_bytes()).hexdigest() != meta["sha256"][relative]:
            raise ValueError(f"Local checksum mismatch for {relative}")
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                if next(reader) != COLUMNS:
                    raise ValueError(f"Unexpected local CSV header for {relative}")
                indices = [int(index) for index, _, _ in reader]
                if indices != list(range(100)):
                    raise ValueError(f"Unexpected indices for {relative}")
                rows += len(indices)
    print(f"Verified {len(files) + len(meta['data'])} files, {rows} prediction rows. No scoring.")


if __name__ == "__main__":
    main()
