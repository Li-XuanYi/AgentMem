"""Post hoc replay. Change the table parser on Fresh, keep packing and credit unchanged."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .catch_policy import _words, _edges, _credit, _pack, _rank
from .catch_run.runner import count, plain, public_events, parquet, PUBLIC, WORK, records, keyed, verify
from .catch_run.metrics import assess, pair_groups
from .readout_audit import ROW, answer


def decode_table(texts):
    for i, text in texts.items():
        rows = [(tuple(v.split(",")), a) for v, a in ROW.findall(text)]
        if len(rows) >= 2 and len({len(x) for x, _ in rows}) == 1:
            return i, rows
    return None, []


def rank(method, texts):
    table, rows = decode_table(texts)
    if not rows:
        return _rank("head_tail", texts)
    query = _words(" ".join(cell for cells, _ in rows for cell in cells))
    terms = {i: _words(s) for i, s in texts.items() if i != table}
    scores = {i: [0, 0., 0., len(words & query)] for i, words in terms.items()}
    if method != "table_lexical":
        for pair, changed in _edges(rows):
            if changed or method == "coverage":
                _credit(pair, terms, scores)
    return [table, *sorted(terms, key=scores.get, reverse=True)]


def commit(row):
    events = public_events(row)
    boundaries = set(row["checkpoint_event_ids"])
    prior = {"C1": [], "coverage": [], "table_lexical": []}
    start = 0
    for end, event in enumerate(events, 1):
        if end < len(events) and event["event_id"] not in boundaries:
            continue
        lengths = {}
        for method, prev in prior.items():
            texts = {i: events[i]["content"] for i in prev + list(range(start, end))}
            for i, s in texts.items():
                if i not in lengths:
                    lengths[i] = count(s)
            prior[method] = _pack(rank(method, texts), texts, lengths, count("\n"), 16384, count)
        start = end
    return prior


def main():
    verify("predict")
    streams = parquet("trajectories", "fresh")
    with ProcessPoolExecutor(max_workers=4) as pool:
        slots = dict(zip(streams, pool.map(commit, streams.values())))
    probes = parquet("probes", "fresh")
    predictions = {k: {m: answer(plain(streams[k]["events"], ids),
                                 {j: probes[k][j] for j in PUBLIC}) for m, ids in picked.items()}
                   for k, picked in slots.items()}
    previous = keyed(records(WORK / "predict-fresh.jsonl"))
    refs = parquet("scoring", "fresh")
    groups = pair_groups(refs)
    report = {}
    for m in ("C1", "coverage", "table_lexical"):
        ok = {k: assess(probes[k], refs[k], pred[m])["success"] for k, pred in predictions.items()}
        report[m] = dict(pcs=sum(all(ok[k] for k in keys) for keys in groups.values()),
                         changed_selections=sum(slots[k][m] != previous[k]["audit"][m]["ids"] for k in slots),
                         differs_from_c1=sum(slots[k][m] != slots[k]["C1"] for k in slots),
                         max_tokens=max(count(plain(streams[k]["events"], slots[k][m])) for k in slots))
    print(report)
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
