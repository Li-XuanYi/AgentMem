"""Keep only audit counts, costs and aggregated evaluation measures in git."""
from pathlib import Path
import json

from experiments.fragment_index.data import read
from . import design, model

ROOT = design.ROOT
DEST = Path(__file__).parent / "results"


def compact(rows):
    return {m:{**{k:v for k,v in r.items() if k != "budgets"},
               "budgets":{k:[v["correct"], v["bytes_total"]] for k,v in r["budgets"].items()}}
            for m,r in rows.items()}


def target(report):
    out = {k:v for k,v in report.items() if k not in
           ("test","official","subsets","same_incoming","forced")}
    for cohort in ("test","official"):
        if cohort in report:
            out[cohort] = compact(report[cohort])
            out[cohort+"_multi"] = {m:v["correct"] for m,v in report["subsets"][cohort]["multi"].items()}
            out[cohort+"_multi_n"] = report["subsets"][cohort]["multi"]["cross"]["n"]
    out["forced"] = {p:{m:[r["selected"],r["correct"],r["gain"],r["loss"]] for m,r in rows.items()}
                     for p,rows in report["forced"].items()}
    out["same_incoming"] = {
        m:{key:{"n": row["n"], "oracle_correct": row["oracle_correct"],
                "methods":{name:[r["correct"],r["gain"],r["loss"]]
                           for name,r in row["methods"].items()},
                "pairs":{name:row["pairs"][name] for name in model.CONTROLS[m] if name in row["pairs"]}}
           for key,row in groups.items()}
        for m,groups in report["same_incoming"].items()}
    return out


def publish(name, obj):
    def dump(x, depth=0):
        raw = json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if not isinstance(x, dict) or len(raw) < 175:
            return raw
        parts = ["  "*(depth+1)+json.dumps(k)+": "+dump(v, depth+1) for k,v in sorted(x.items())]
        return "{\n" + ",\n".join(parts) + "\n" + "  "*depth + "}"
    text = dump(obj)
    if json.loads(text) != obj:
        raise ValueError("invalid report")
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / (name+".json")).write_text(text+"\n", encoding="utf8", newline="\n")


def main():
    for stage in ("design","fit","predict","score","native"):
        design.verify(stage)
    fit = read(ROOT/"fit.json")
    weights = fit.pop("params")
    assert all(v["success"] for v in fit["optimization"].values())
    public = dict(fit=fit, raw_design=read(ROOT/"design.json"), predict_seconds=read(ROOT/"timing.json"),
                  predictions_sha256=design.checksum(ROOT/"predictions.json"),
                  j2_weights=weights["j2"][:2], j1_parameter_count=len(weights["j1"]))
    publish("training", public)
    for split in ("lme","beam"):
        publish(split, target(read(ROOT/(split+".json"))))
    native = read(ROOT/"native.json")
    native["prespecified"] = read(ROOT/"validation.json")
    publish("source", native)
    publish("funnel", read(ROOT/"funnel.json"))


if __name__ == "__main__":
    main()
