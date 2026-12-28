"""Save bounded archives and slates before scoring. Reuse unchanged prior controls."""
import argparse
from pathlib import Path

import numpy as np

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.intervals import run as previous
from experiments.intervals.evaluate import compare, evaluate
from experiments.intervals.writer import Live
from .learn import teachers
from .writer import run, split

ROOT = Path(".aris/reserve55")
REPORTS = ROOT/"reports"
BUDGETS = (16384, 8192, 32768)
CONTROLS = ("cite", "A", "C", "binary", "fifo", "shapley", "raw", "full")


def prepare(sessions, games):
    stats = []
    for s, g in zip(sessions, games, strict=True):
        x = Live(sum(s, [])).x
        stats.append((x.T@x, {"cite": x.T@g.required.sum(0)}))
    return stats


def freeze():
    sessions, scores, games = previous.corpus()
    stats = prepare(sessions, games)
    past = read(previous.ROOT/"manifest.json")
    files = {}
    for budget in BUDGETS:
        path = f"archive{budget}.json"
        old = read(previous.ROOT/path, past[path])
        stores = {k: old["stores"][k] for k in CONTROLS}
        usage, training = {}, []
        for i in range(len(sessions)):
            def hidden(values):
                return values[:i]+[None]+values[i+1:]
            policies, report = teachers(hidden(sessions), hidden(games), hidden(stats), budget, i)
            training.append(report)
            variants = {name: (w, "slots", 1) for name, w in policies.items()}
            w = policies["base"]
            variants.update(bins=(w, "bins", 1), uniform=(w, "uniform", 1),
                            more=(w, "slots", 0), two=(w, "slots", 2),
                            copy=(w, "raw", 0), cost=(w, "density", 0),
                            learned_raw=(policies["learn"], "raw", 0),
                            learned_cost=(policies["learn"], "density", 0))
            for name, (weights, mode, copies) in variants.items():
                data, used = run(sessions[i], weights, budget, mode, copies)
                ids = sorted(t.index for t in split(data)[0])
                if name in ("copy", "cost"):
                    anchor = "raw" if name == "copy" else "cite"
                    assert ids == sorted(stores[anchor][i])
                    continue
                stores.setdefault(name, []).append(ids)
                usage.setdefault(name, []).append(used)
                if budget == BUDGETS[0] and name == "base":
                    ROOT.mkdir(parents=True, exist_ok=True)
                    blob = ROOT/f"state{i}.bin"
                    blob.write_bytes(data)
                    files[blob.name] = checksum(blob)
            print(budget, i, "archived", flush=True)
        slate = previous.retrieve(scores, stores)
        save(ROOT/path, dict(stores=stores, usage=usage, training=training, slates=slate))
        files[path] = checksum(ROOT/path)
    save(ROOT/"manifest.json", files)


def grade():
    files = read(ROOT/"manifest.json")
    for name, digest in files.items():
        if checksum(ROOT/name) != digest:
            raise ValueError("changed archive")
    save(REPORTS/"manifest.json", files)
    for budget in BUDGETS:
        path = f"archive{budget}.json"
        archive = read(ROOT/path, files[path])
        picks = {k: [row[:5] for row in v] for k, v in archive["slates"].items()}
        report = evaluate(picks, archive["stores"])
        report.pop("primary")
        report["primary"] = compare(report["folds"], "learn", "base")
        report["comparisons"] = {k: compare(report["folds"], "learn", k)
                                 for k in report["methods"] if k != "learn"}
        report["usage"] = archive["usage"]
        report["training"] = archive["training"]
        report["reference"] = "gain and loss refer to cite. C refers to the prior pair writer."
        offset = 0
        from experiments.exchange.native import original
        for group, fold in zip(original(), report["folds"], strict=True):
            hits = {}
            for m in ("base", "learn"):
                hits[m] = np.array([g.issubset(row) for (_, _, g), row in
                                    zip(group, picks[m][offset:offset+len(group)], strict=True)])
            offset += len(group)
            fold.update(repairs=int((hits["learn"] & ~hits["base"]).sum()),
                        harms=int((hits["base"] & ~hits["learn"]).sum()))
        print(budget, report["primary"])
        print({m: r["correct"] for m, r in report["methods"].items()})
        save(REPORTS/path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "grade"))
    globals()[parser.parse_args().stage]()
