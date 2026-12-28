"""Export aggregate comparisons, never questions, labels or individual predictions."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import audit, pool, run
from .inputs import ROOT
from experiments.fragment_index.data import read

DEST = Path(__file__).parent/"results"


def diagnosis(split, packets, ranks, report):
    """Post-hoc decomposition. Inspect displacements, do not select new actions."""
    refs = audit.support(split, packets)
    counts = defaultdict(Counter)
    for i, gold in refs.items():
        row = ranks[i]
        original = row["cross"]
        g = set(gold)
        # Any deployment action moving at most two records retains the first three.
        start = g <= set(original)
        stable = g <= set(original[:3])
        for method in ("d1", "d2", "d2_direct", "d2_single", "d2_additive", "grid"):
            predicted = row[method]
            after = g <= set(predicted)
            changes = len(set(predicted)-set(original))
            stats = counts[method]
            stats[f"added_{changes}"] += 1
            if method.startswith("d2"):
                assert changes <= 2 and set(original[:3]) <= set(predicted)
            if stable:
                stats["stable"] += 1
            if start and not stable:
                stats["exposed"] += 1
            if start and not after:
                stats["lost"] += 1
                stats["lost_after_one"] += int(changes == 1)
                for j, doc in enumerate(original, 1):
                    stats[f"lost_evidence_rank_{j}"] += int(doc in g and doc not in predicted)
            if not start and after:
                stats["fixed"] += 1
                stats["fixed_after_one"] += int(changes == 1)
                stats["fixed_multi"] += int(len(g) > 1)
            stats["changed_order_or_set"] += int(predicted != original)
            stats["changed_set"] += int(changes > 0)
    for m, stat in counts.items():
        assert report["test"]["cross"]["correct"] + stat["fixed"] - stat["lost"] == report["test"][m]["correct"]
    return dict(counts)


def compact(report):
    out = {k: report[k] for k in ("split", "questions", "clusters", "audit", "native_evaluations",
           "source_sha256", "runner_sha256", "evaluator_sha256", "references", "primary",
           "mechanism", "pairs") if k in report}
    for cohort in ("test", "official"):
        if cohort not in report:
            continue
        out[cohort] = {
            method: {**{k: val for k, val in row.items() if k != "budgets"},
                     "by_budget": {b: [v["correct"], v["bytes_total"]] for b, v in row["budgets"].items()}}
            for method, row in report[cohort].items()}
        out[cohort+"_subsets"] = {
            name: dict(n=group["cross"]["n"], correct={m: v["correct"] for m,v in group.items()})
            for name,group in report["subsets"][cohort].items()}
    out["budget_vs_cross"] = {
        b: {m: row["cross"] for m,row in group.items()} for b,group in report["budget_pairs"].items()}
    return out


def write(name, obj):
    # Short, stable JSON lines for numeric rows, indented for the group hierarchy.
    def pretty(x, depth):
        raw = json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if not isinstance(x, dict) or len(raw) <= 175:
            return raw
        parts = ["  "*(depth+1) + json.dumps(k) + ": " + pretty(v, depth+1)
                 for k, v in sorted(x.items())]
        return "{\n" + ",\n".join(parts) + "\n" + "  "*depth + "}"
    text = pretty(obj, 0)
    assert json.loads(text) == obj
    (DEST/(name+".json")).write_text(text+"\n", encoding="utf8", newline="\n")


def main():
    for stage in ("fit","predict","score"):
        run.verify(stage)
    packets, _ = pool.inputs()
    ranks = read(ROOT/"predictions.json")
    cost = read(ROOT/"audit.json")
    DEST.mkdir(exist_ok=True)
    for split in ("lme","beam"):
        report = read(ROOT/(split+".json"))
        out = compact(report)
        out["displacements"] = diagnosis(split, packets[split], ranks[split], report)
        assert out["test"]["cross"]["correct"] == cost[split]["totals"]["top5_base"]
        write(split, out)
        print(split, out["displacements"]["d2"])
    for key in ("audit","exact","babi","catch","mask","many"):
        write(key, read(ROOT/(key+".json")))
    train = read(ROOT/"fit.json")
    train["grid_weights"] = train.pop("models")["grid"]
    write("costs", dict(fit=train, encoding=read(ROOT/"encoding.json"),
                        pool=read(ROOT/"pool_stats.json"), cross=read(ROOT/"cross_stats.json"),
                        predict_seconds=read(ROOT/"timing.json"),
                        predictions_sha256=run.checksum(ROOT/"predictions.json")))


if __name__ == "__main__":
    main()
