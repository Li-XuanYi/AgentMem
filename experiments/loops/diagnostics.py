"""Read-only post-hoc accounting of crossed preferences and possible bit errors."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / "results"


def threshold(da, ds):
    """Error probability at which following a symmetric noisy receipt ties always keeping."""
    if da <= 0 or ds >= 0:
        raise ValueError("the two histories must have opposite strict preferences")
    return da / (da - ds)


def flip_details(split):
    audit = json.loads((ROOT / f"{split}_audit.json").read_text(encoding="utf8"))
    idx = {(x["seed"], x["op"], x["moment"]): x for x in audit["cases"]}
    points, details = [], []
    with (ROOT / f"{split}_pairs.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if not r["clean"] == r["flip"] == "True":
                continue
            item = idx[int(r["seed"]), r["op"], int(r["moment"])]
            da, ds = float(r["da"]), float(r["ds"])
            point = dict(seed=item["seed"], op=item["op"], gap=item["gap"],
                         verb=item["verb"], strict=item["strict"], da=da, ds=ds,
                         threshold=threshold(da, ds),
                         beats_best_constant=min(da, -ds) / 2)
            lift = point["beats_best_constant"]
            assert abs(lift - float(r["value"])) < 1e-12
            if item["strict"]:
                points.append(point)
            details.append(point)

    def stats(selected):
        if not selected:
            return {"n": 0}
        p = [x["threshold"] for x in selected]
        return dict(n=len(p), below_one_percent=sum(x < .01 for x in p),
                    median=median(p), minimum=min(p), maximum=max(p))

    return dict(all_flips=stats(details), strict_flips=stats(points), rows=details)


if __name__ == "__main__":
    for split in ("train", "boss", "visit"):
        if (ROOT / (split + "_audit.json")).exists():
            out = flip_details(split)
            (ROOT / (split + "_costs.json")).write_text(
                json.dumps(out, sort_keys=True, indent=2) + "\n", encoding="utf8", newline="\n")
            print(split, out["strict_flips"])
