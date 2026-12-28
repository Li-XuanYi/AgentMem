"""Turn packets for frozen encoders. Never return answers, identifiers or timestamps."""
import re
from time import perf_counter
from pathlib import Path
import numpy as np

from experiments.fragment_index import beam_data
from experiments.fragment_index.data import HASH, SOURCE, TARGET, read, save, target_inputs
from experiments.fragment_index.run import checksum

ROOT = Path(".aris/delivery38")


def make_packet(groups, questions):
    return dict(docs=[t for group in groups for t in group], queries=questions,
                lengths=[len(group) for group in groups])


def locomo(rows):
    packets, supports = [], []
    for row in rows:
        c = row["conversation"]
        sessions = [c[k] for k in sorted((k for k in c if re.fullmatch(r"session_\d+", k)),
                                         key=lambda k: int(k.split("_")[1]))]
        order = [t["dia_id"] for session in sessions for t in session]
        positions = {did: i for i, did in enumerate(order)}
        if len(positions) != len(order):
            raise ValueError("ambiguous LoCoMo reference")
        questions, labels = [], []
        for item in row["qa"]:
            gold = item.get("evidence") or []
            if int(item["category"]) == 5 or not gold or not all(x in positions for x in gold):
                continue
            questions.append(item["question"])
            labels.append(sorted({positions[x] for x in gold}))
        packets.append(make_packet([[t["text"] for t in s] for s in sessions], questions))
        supports.extend(labels)
    return packets, supports


def packets():
    training, gold = locomo(read(SOURCE, HASH[SOURCE]))
    lme = [make_packet(target_inputs(r), [r["question"]]) for r in read(TARGET, HASH[TARGET])]
    beam = [make_packet(row["docs"], row["queries"])
            for row in beam_data.load(unit="message", annotate=False)]
    if (len(training), len(gold), len(lme), len(beam)) != (10, 1527, 500, 20):
        raise AssertionError("cohort mismatch")
    return {"train": training, "lme": lme, "beam": beam}


def queries(sets):
    for split, groups in sets.items():
        for number, group in enumerate(groups):
            for q in group["queries"]:
                yield split, number, q, group


def main():
    from experiments.decision_memory.dense import minilm
    import torch
    import transformers
    start = perf_counter()
    ROOT.mkdir(exist_ok=True, parents=True)
    datasets = packets()
    vocabulary = {}
    counts = {}
    for name, groups in datasets.items():
        for group in groups:
            for s in group["queries"] + group["docs"]:
                vocabulary.setdefault(s, len(vocabulary))
        counts[name] = dict(docs=sum(len(g["docs"]) for g in groups),
                            questions=sum(len(g["queries"]) for g in groups),
                            raw=sum(len(s.encode()) for g in groups for s in g["docs"]))
    save(ROOT/"packets.json", datasets)
    save(ROOT/"vocab.json", vocabulary)
    torch.set_num_threads(7)
    minilm.BATCH_SIZE = 96
    print(counts, len(vocabulary), flush=True)
    vectors, meta = minilm.encode(list(vocabulary), torch.device("cpu"))
    np.save(ROOT/"vectors.npy", vectors.numpy(), allow_pickle=False)
    save(ROOT/"encoding.json", dict(counts=counts, seconds=perf_counter()-start,
         model=minilm.MODEL, revision=minilm.REVISION, **meta, torch=torch.__version__,
         transformers=transformers.__version__,
         files={name:checksum(ROOT/name) for name in ("packets.json", "vocab.json", "vectors.npy")}))


if __name__ == "__main__":
    main()
