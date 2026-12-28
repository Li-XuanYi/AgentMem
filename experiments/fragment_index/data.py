"""Data and encoding only. Cached vectors simulate one-time calls to a frozen encoder."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

SOURCE = Path(".aris/lme-prep/locomo10.json")
TARGET = Path(".aris/longmemeval/longmemeval_s_cleaned.json")
ROOT = Path(".aris/fragment37")
HASH = {
    SOURCE: "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    TARGET: "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
}


def read(path, expected=None):
    data = path.read_bytes()
    if expected and sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected input file {path}")
    return json.loads(data)


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")), encoding="utf-8")


def blocks(turns):
    """Pack complete turns in order. Split a turn that alone exceeds 64 words."""
    out, carry = [], []
    for turn in turns:
        words = turn.split()
        if carry and len(words) + len(carry) > 64:
            out.append(" ".join(carry))
            carry = []
        if len(words) > 64:
            end = ((len(words) - 1) // 64) * 64
            out.extend(" ".join(words[i:i + 64]) for i in range(0, end, 64))
            words = words[end:]
        carry.extend(words)
    if carry:
        out.append(" ".join(carry))
    return out or [""]


def views(chunk):
    words = chunk.split()
    return chunk, " ".join(words[::2]), " ".join(words[1::2])


def target_inputs(row):
    # Neither the presence nor the value of labels can influence these inputs.
    return [[turn["content"] for turn in session if turn["role"] == "user"]
            for session in row["haystack_sessions"]]


def training(rows):
    out, audit = [], Counter()
    for row in rows:
        history = row["conversation"]
        keys = sorted((k for k in history if re.fullmatch(r"session_\d+", k)),
                      key=lambda k: int(k.split("_")[-1]))
        owners = {}
        docs = []
        for i, k in enumerate(keys):
            docs.append([turn["text"] for turn in history[k]])
            for turn in history[k]:
                address = turn["dia_id"]
                if address in owners:
                    raise ValueError("ambiguous LoCoMo citation")
                owners[address] = i
        qa = []
        for q in row["qa"]:
            refs = q.get("evidence") or []
            if int(q["category"]) == 5:
                audit["adversarial"] += 1
            elif not refs:
                audit["empty"] += 1
            elif any(r not in owners for r in refs):
                audit["unmapped"] += 1
            else:
                qa.append((q["question"], sorted({owners[r] for r in refs})))
                audit["eligible"] += 1
        out.append((docs, qa))
        audit["sessions"] += len(docs)
    return out, dict(audit)


def inventory():
    mapping = {}
    def add(text):
        mapping.setdefault(text, len(mapping))
    def sessions(docs):
        for turns in docs:
            for chunk in blocks(turns):
                for txt in views(chunk):
                    add(txt)
    train, audit = training(read(SOURCE, HASH[SOURCE]))
    for docs, qa in train:
        sessions(docs)
        for question, _ in qa:
            add(question)
    for item in read(TARGET, HASH[TARGET]):
        sessions(target_inputs(item))
        add(item["question"])
    return list(mapping), audit


def main():
    import numpy as np
    import torch
    import transformers
    from time import perf_counter
    from experiments.decision_memory.dense import minilm
    torch.set_num_threads(7)
    start = perf_counter()
    ROOT.mkdir(exist_ok=True, parents=True)
    texts, audit = inventory()
    minilm.BATCH_SIZE = 96
    print(len(texts), audit, flush=True)
    vectors, metadata = minilm.encode(texts, torch.device("cpu"))
    np.save(ROOT / "vectors.npy", vectors.numpy(), allow_pickle=False)
    save(ROOT / "texts.json", texts)
    save(ROOT / "encode.json", dict(**metadata, train=audit, elapsed=perf_counter() - start,
         batch_size=minilm.BATCH_SIZE, model=minilm.MODEL, revision=minilm.REVISION,
         torch=torch.__version__, transformers=transformers.__version__,
         texts=sha256((ROOT / "texts.json").read_bytes()).hexdigest(),
         vectors=sha256((ROOT / "vectors.npy").read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
