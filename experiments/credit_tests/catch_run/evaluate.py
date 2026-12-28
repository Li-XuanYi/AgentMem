"""Post-seal evaluation only. Publish aggregates, never raw case records."""

from collections import Counter, defaultdict
import json

from .metrics import Inference, SEED, N_BOOT, assess, holm, pair_groups
from .runner import (DATA, HERE, POST, PRE, SPLITS, WINDOW, WORK, count, digest,
                     invoke, keyed, parquet, plain, records, verify)

ORACLE = "required_plus_rule"
METHODS = PRE + POST + (ORACLE,)
TESTS = (WINDOW, "coverage", "table_lexical", "head_tail")


def score_split(split):
    references = parquet("scoring", split)
    probes = parquet("probes", split)
    streams = parquet("trajectories", split)
    saved = keyed(records(WORK / f"predict-{split}.jsonl"))
    if not (references.keys() == probes.keys() == streams.keys() == saved.keys()):
        raise ValueError("mismatched cases")
    groups = pair_groups(references)
    cluster_keys = [references[keys[0]]["cluster_id"] for keys in groups.values()]
    infer = Inference(cluster_keys)
    cores = {(r["cluster_id"], r["core_id"]) for r in references.values()}
    if len(cores) != len(infer.groups) or len({x[1] for x in cores}) != len(cores):
        raise ValueError("core / cluster mismatch")
    structure = Counter()
    changes = defaultdict(Counter)
    variants = defaultdict(dict)
    for key, ref in references.items():
        events = streams[key]["events"]
        idx = {e["event_id"]: i for i, e in enumerate(events)}
        required = {idx[x] for x in ref["required_event_ids"]}
        rule = idx[ref["rule_event_id"]]
        oracle = sorted(required | {rule})
        text = plain(events, oracle)
        n = count(text)
        if not required or n > 16384:
            raise ValueError("invalid evidence")
        item = saved[key]
        predictions = item["predictions"]
        audit = item["audit"]
        if set(predictions) != set(PRE + POST) or set(audit) != set(predictions):
            raise ValueError("incomplete sealed methods")
        predictions[ORACLE] = invoke(text, probes[key])
        audit[ORACLE] = dict(ids=oracle, tokens=n, charged=n)
        table = item["table"]
        structure.update(injective=int(table["rows"] == table["actions"] > 0),
                         all_edges=int(table["edges"] == table["possible_edges"] > 0),
                         edges=table["edges"], possible_edges=table["possible_edges"])
        for method in METHODS:
            meta = audit[method]
            ids = set(meta["ids"])
            result = assess(probes[key], ref, predictions[method])
            result.update(required=required <= ids, rule=rule in ids,
                          combined=required <= ids and rule in ids,
                          charged=meta["charged"], tokens=meta["tokens"])
            variants[method][key] = result
            if method not in ("C1", ORACLE):
                base = set(audit["C1"]["ids"])
                delta = changes[method]
                delta.update(changed_sets=int(base != ids),
                             changed_outputs=int(predictions["C1"] != predictions[method]),
                             c1_only_events=len(base - ids), other_only_events=len(ids - base),
                             changed_texts=int(plain(events, sorted(base)) != plain(events, sorted(ids))))
    outcomes = {}
    summaries = {}
    for method, v in variants.items():
        pair_counts = {name: [int(all(v[k][name] for k in keys)) for keys in groups.values()]
                       for name in ("success", "state", "action", "required", "combined", "rule")}
        pcs = outcomes[method] = pair_counts["success"]
        ci = infer.effect(pcs)
        summary = dict(pairs={name: sum(rows) for name, rows in pair_counts.items()},
                       variants={name: sum(r[name] for r in v.values())
                                 for name in ("success", "state", "action", "abstain", "valid",
                                              "mapping_error", "required", "rule", "combined")},
                       max_tokens=max(r["tokens"] for r in v.values()),
                       max_charged=max(r["charged"] for r in v.values()),
                       mean_charged=sum(r["charged"] for r in v.values()) / len(v),
                       status=Counter(r["status"] for r in v.values()),
                       pcs={k: ci[k] for k in ("point", "lo", "hi")})
        summaries[method] = summary
    for method, delta in changes.items():
        diff = [a - b for a, b in zip(outcomes["C1"], outcomes[method])]
        delta.update(dict(repaired=diff.count(1), regressed=diff.count(-1)))
        delta.update(infer.effect(diff))
    for method, value in holm({m: changes[m]["p"] for m in TESTS}).items():
        changes[method]["holm_p"] = value
    return dict(pairs=len(groups), variants=len(saved), source_clusters=len(infer.groups),
                structure=structure, methods=summaries, c1_minus=changes)


def evaluate():
    result = dict(seed=SEED, resamples=N_BOOT)
    for split in SPLITS:
        result[split] = score_split(split)
        print(split, result[split]["structure"],
              {m: (r["pairs"]["success"], r["pairs"]["combined"], r["variants"]["abstain"])
               for m, r in result[split]["methods"].items()}, flush=True)
    seals = {name: dict(manifest=verify(name), sha256=digest(WORK / (name + ".json")))
             for name in ("commit", "predict")}
    seals["score_inputs"] = {str(path.as_posix()): digest(path) for path in
                             [DATA / "scoring" / f"{s}.parquet" for s in SPLITS]}
    for name, data in (("seals", seals), ("metrics", result)):
        (HERE / f"{name}.json").write_text(json.dumps(data, sort_keys=True, indent=2) + "\n",
                                           encoding="utf8")
