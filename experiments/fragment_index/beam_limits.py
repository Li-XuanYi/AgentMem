"""Post-score, per-question BEAM message bounds under independent cut changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np

from . import banks, beam_data, credit, index
from .beam import OUT
from .data import ROOT, read, save
from .limits import limits
from .run import checksum, top5, verify

BASES = ("half", "w3")
WRITERS = tuple(m for m in banks.METHODS if m == "half" or m.startswith("w3"))


def _group():
    return dict(n=0, all_choices_succeed=0, all_choices_fail=0, variable=0,
                min_edits={m: Counter() for m in BASES},
                repairs_by_side={m: Counter(promote=0, suppress=0, either=0, need_both=0)
                                 for m in BASES})


def _count(group, bounds):
    group["n"] += 1
    bound = bounds["half"]
    key = ("all_choices_succeed" if bound["always"] else
           "all_choices_fail" if bound["min_edits"] is None else "variable")
    group[key] += 1
    for name, bound in bounds.items():
        edits = bound["min_edits"]
        group["min_edits"][name]["impossible" if edits is None else str(edits)] += 1
        if edits:
            p, s = bound["promote_only"], bound["suppress_only"]
            side = "either" if p and s else "promote" if p else "suppress" if s else "need_both"
            group["repairs_by_side"][name][side] += 1


def replay(episodes, predictions, models, lookup):
    """Build the alternatives once per conversation and verify even unscored ranks."""
    if set(models) != set(WRITERS) - {"half"}:
        raise ValueError("unexpected BEAM writers")
    result = dict(total=0, replayed=0, all=_group(), at_most_five=_group())
    for d, (item, ranks) in enumerate(zip(episodes, predictions, strict=True)):
        features, arrays = index.alternatives(item["docs"], item["queries"], lookup)
        choices = [dict(half=(len(x)-1)//2, **credit.select(models, x)) for x in features]
        cuts = {m: [c[m] for c in choices] for m in WRITERS}
        if len(item["queries"]) != len(ranks):
            raise ValueError("question count mismatch")
        for q, (frozen, gold) in enumerate(zip(ranks, item["evidence"], strict=True)):
            values = [a[q].tolist() for a in arrays]
            for name, base in cuts.items():
                if top5([v[j] for v, j in zip(values, base)]) != frozen[name]:
                    raise ValueError(f"top five differ for {name} at {d}/{q}")
                result["replayed"] += 1
            result["total"] += 1
            if gold is None:
                continue
            bounds = {m: limits(values, cuts[m], gold) for m in BASES}
            _count(result["all"], bounds)
            if len(gold) <= 5:
                _count(result["at_most_five"], bounds)
    return result


def _references(python):
    if not python:
        return beam_data.load(annotate=True, unit="message")
    # Keep ranking in the prediction environment even if only a second Python has Arrow.
    code = ("import json, sys\nfrom experiments.fragment_index.beam_data import load\n"
            "sys.stdout.buffer.write(json.dumps(load(annotate=True, unit='message'), "
            "ensure_ascii=False).encode('utf-8'))")
    return json.loads(subprocess.check_output([python, "-B", "-c", code]))


def explain(reference_python=None):
    summary = read(OUT / "summary.json")
    verify("fit")
    for filename, digest in read(OUT / "seal.json").items():
        if checksum(Path(filename)) != digest:
            raise ValueError("changed BEAM predictions or inputs")
    for filename, digest in read(OUT / "encoding.json")["files"].items():
        if checksum(OUT / filename) != digest:
            raise ValueError("changed BEAM encoding cache")
    episodes = _references(reference_python)
    if [{k: item[k] for k in ("queries", "docs")} for item in episodes] != read(OUT / "inputs.json"):
        raise ValueError("BEAM input differs from that used at prediction")
    keys = read(OUT / "vocabulary.json")
    vectors = np.load(OUT / "vectors.npy", mmap_mode="r", allow_pickle=False)
    result = replay(episodes, read(OUT / "predictions.json"), read(ROOT / "fit.json")["models"],
                    lambda text: vectors[keys[text]])
    coverage = (len(episodes), sum(len(item["docs"]) for item in episodes),
                result["total"], result["replayed"], result["all"]["n"], result["at_most_five"]["n"])
    if coverage != (20, 5732, 400, 3200, 354, 304):
        raise ValueError(f"unexpected BEAM coverage: {coverage}")
    for m in BASES:
        if result["all"]["min_edits"][m]["0"] != summary["results"]["all"][m]["correct"]:
            raise ValueError(f"BEAM score mismatch for {m}")
    save(OUT / "limits.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", help="optional Python with pyarrow for BEAM input only")
    print(json.dumps(explain(parser.parse_args().reference_python), indent=2))
