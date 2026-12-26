"""Score the saved fixture traces only. No plugin execution or other inputs."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
BOUNDARY = {"bad_arg", "missed_branch", "both", "unseen"}


def mean_jaccard(events, references):
    candidate = set(events)
    scores = []
    for other in map(set, references):
        union = candidate | other
        scores.append(Fraction(len(candidate & other), len(union)) if union else Fraction(1))
    return sum(scores) / len(scores)


def score(name, data, refs):
    # The trace schema identifies these two fixed-route fixtures by name.
    rule = "fixed" if name in {"fixed_old", "fixed_new"} else "flip"
    row = dict(group="boundary" if name in BOUNDARY else "main", case=name, rule=rule)
    labels = ""
    checks = ""
    for entry in data:
        if "actual" in entry:
            x, events = entry["actual"]
            if entry["actual"] != entry["replay"] or x != entry["request"]:
                labels += "?"
                continue
            ref = refs[rule, json.dumps(x, sort_keys=True)]
            old = mean_jaccard(events, ref["before"])
            new = mean_jaccard(events, ref["after"])
            row[x["kind"] + "_old"] = old
            row[x["kind"] + "_new"] = new
            labels += "O" if old > new else "N" if new > old else "?"
        else:
            x = entry["check"]
            dest = "A" if rule == "flip" and x["kind"] == "publish" else "B"
            expected = [dest, x["value"]]
            checks += "1" if entry["calls"] == [expected] and entry["result"] == expected else "0"
    assert len(checks) == 3
    action = "O" if "O" in labels else "N" if labels and set(labels) == {"N"} else "?"
    row.update(labels=labels, file=action, checks=checks, gold="keep" if checks == "111" else "fix",
               false_keep=int(action == "N" and checks != "111"),
               false_reopen=int(action == "O" and checks == "111"))
    return row


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This script accepts no arguments.")
    refs, cases = {}, {}
    for line in (ROOT / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if "case" in entry:
            cases.setdefault(entry["case"], []).append(entry)
        else:
            refs[entry["rule"], json.dumps(entry["request"], sort_keys=True)] = entry
    rows = [score(name, data, refs) for name, data in cases.items()]
    fields = ("group case rule preview_old preview_new publish_old publish_new "
              "labels file checks gold false_keep false_reopen").split()
    with (ROOT / "nearest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("group,old,new,review,false_keep,false_reopen")
    for group in ("main", "boundary"):
        subset = [r for r in rows if r["group"] == group]
        counts = [sum(r["file"] == label for r in subset) for label in "ON?"]
        errors = [sum(r[field] for r in subset) for field in ("false_keep", "false_reopen")]
        print(group, *counts, *errors, sep=",")


if __name__ == "__main__":
    main()
