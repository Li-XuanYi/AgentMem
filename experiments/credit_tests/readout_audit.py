"""Post hoc format audit. Never loaded by the sealed CATCH writer, reader or runner."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from .catch_reader import _table
from .catch_run.metrics import assess, pair_groups
from .catch_run.runner import PUBLIC, PRE, POST, WORK, keyed, parquet, plain, records, verify


ROW = re.compile(r"(?m)^\s*(F\d+/\w+(?:,F\d+/\w+)*)\s*->\s*(STEP-\d+)\b")
LEX = re.compile(r"Authoritative signal lexicon for ledger (\w+): ([^.\n]+)")
CLAIM = re.compile(r"\b(\w+) (F\d+/\w+)\. Current signed signal\.")
MAPPING = re.compile(r"(F\d+/\w+) means (\w+)=(\w+)")
ROOT = Path(__file__).parent


def audit_rows(text):
    rows = [(a.split(","), b) for a, b in ROW.findall(text)]
    edge = changed = 0
    for (x, u), (y, v) in combinations(rows, 2):
        if len(x) == len(y) and sum(a != b for a, b in zip(x, y)) == 1:
            edge += 1
            changed += int(u != v)
    return len(rows), len(set(b for _, b in rows)), edge, changed


def parse_codes(text, probe):
    """Use only public table, codebook and signed signals, never padded lengths or IDs."""
    schema = json.loads(probe["state_legend"])
    tables = [(codes.split(","), action) for codes, action in ROW.findall(text)
              if action in probe["action_choices"]]
    dictionary = LEX.findall(text)
    if len(dictionary) != 1:
        return None
    name, block = dictionary[0]
    meanings = {code: (k, v) for code, k, v in MAPPING.findall(block)
                if k in schema and v in schema[k]}
    signals = {code for ledger, code in CLAIM.findall(text) if ledger == name}
    if len(signals) != len(schema) or not signals <= meanings.keys():
        return None
    state = dict(meanings[s] for s in sorted(signals))
    matches = {a for codes, a in tables if set(codes) == signals}
    if set(state) != set(schema) or len(matches) != 1:
        return None
    return dict(decision="act", action=next(iter(matches)), state=state,
                rationale="The signed signals and their ledger lexicon select one step.")


def answer(text, probe):
    output = parse_codes(text, probe)
    if output is None:
        output = dict(decision="abstain", action=None, state=dict.fromkeys(json.loads(probe["state_legend"])),
                      rationale="Incomplete or ambiguous table, lexicon or signed field.")
    return {"status": "ok", "output": output}


def main():
    verify("commit")
    verify("predict")
    probes = parquet("probes", "fresh")
    streams = parquet("trajectories", "fresh")
    saved = keyed(records(WORK / "predict-fresh.jsonl"))
    counts = Counter()
    results = defaultdict(dict)
    for key, item in saved.items():
        events = streams[key]["events"]
        probe = {s: probes[key][s] for s in PUBLIC}
        raw = plain(events, list(range(len(events))))
        n, actions, edge, change = audit_rows(raw)
        counts.update(rows=n, injective=int(actions == n > 0), edges=edge, changing=change,
                      original_row_count_diff=int(n != item["table"]["rows"]),
                      old_table_accepted=int(bool(_table(raw, probe["action_choices"],
                                                         json.loads(probe["state_legend"]))[0])))
        for method in PRE + POST:
            artifact = plain(events, sorted(item["audit"][method]["ids"]))
            results[method][key] = answer(artifact, probe)
    # New predictions above are generated without the evaluator file.
    references = parquet("scoring", "fresh")
    groups = pair_groups(references)
    for key, ref in references.items():
        events = streams[key]["events"]
        needed = set(ref["required_event_ids"]) | {ref["rule_event_id"]}
        ids = [i for i, e in enumerate(events) if e["event_id"] in needed]
        probe = {s: probes[key][s] for s in PUBLIC}
        results["minimal"][key] = answer(plain(events, ids), probe)
        for i in ids:
            without = answer(plain(events, [j for j in ids if j != i]), probe)
            counts["deletions"] += 1
            counts["successful_deletions"] += int(assess(probe, ref, without)["success"])
    report = dict(format=dict(counts), methods={})
    for method, answers in results.items():
        scores = {k: assess(probes[k], references[k], x) for k, x in answers.items()}
        report["methods"][method] = dict(
            variants=len(scores), valid=sum(s["valid"] for s in scores.values()),
            abstain=sum(s["abstain"] for s in scores.values()),
            pcs=sum(all(scores[k]["success"] for k in keys) for keys in groups.values()))
    print(report)
    (ROOT / "readout_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
