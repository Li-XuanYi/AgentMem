"""Offline success tables from the frozen BABILong and CATCH checks."""


def _catch(split):
    import json
    import pyarrow.parquet as pq

    from . import catch_check as check

    runner = check.runner
    seals = json.loads((runner.HERE / "seals.json").read_text(encoding="utf8"))
    for kind, stage in (("probes", "predict"), ("trajectories", "commit"), ("scoring", None)):
        path = runner.DATA / kind / f"{split}.parquet"
        expected = seals[stage]["manifest"]["files"] if stage else seals["score_inputs"]
        if runner.digest(path) != expected[path.as_posix()]:
            raise ValueError(f"Changed CATCH input: {kind}/{split}")

    # As in catch_check.audit, finish all predictions before opening the scoring columns.
    probes = {k: {p: row[p] for p in runner.PUBLIC}
              for k, row in runner.parquet("probes", split).items()}
    streams = runner.parquet("trajectories", split)
    predictions = {}
    for key, probe in probes.items():
        texts = [e["content"] for e in runner.public_events(streams[key])]
        predictions[key] = check.predict((split, texts, probe))[2]
    del streams
    refs = runner.keyed(pq.read_table(runner.DATA / "scoring" / f"{split}.parquet",
                                      columns=["case_id", "expected_action", "expected_state"]).to_pylist())
    if refs.keys() != probes.keys():
        raise ValueError("Mismatched CATCH scoring keys")
    for key, outputs in predictions.items():
        scores = [check.assess(probes[key], refs[key], p) for p in outputs]
        if any(s["action"] != s["success"] for s in scores):
            raise ValueError("CATCH action and full answer checks diverged")
        yield split, [bool(s["action"]) for s in scores]


def cases():
    """Yield (dataset, list[bool]). In each mask, bit i selects event i in time order."""
    from . import babi_check as check

    check.verify_assets()
    grade = check.study.grader()
    for task in check.TASKS:
        rows = check.study.data(task, "16k")
        if len(rows) != 100:
            raise ValueError("Expected 100 BABILong questions per task")
        for row in rows:
            yield task, check.truth_table(task, row, grade)[1]
    for split in ("source_native", "fresh"):
        yield from _catch(split)


if __name__ == "__main__":
    from itertools import groupby

    print("dataset cases subsets successes empty_success full_success", flush=True)
    for dataset, group in groupby(cases(), key=lambda item: item[0]):
        totals = [0] * 5
        for _, bits in group:
            if not bits or len(bits) & (len(bits)-1) or any(type(b) is not bool for b in bits):
                raise ValueError("Invalid Boolean table")
            counts = (1, len(bits), sum(bits), bits[0], bits[-1])
            totals = [a + b for a, b in zip(totals, counts)]
        print(dataset, *totals, flush=True)
