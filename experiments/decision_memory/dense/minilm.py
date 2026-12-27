"""Offline all-MiniLM-L6-v2 cosine scores for LongMemEval session retrieval.

Run from the repository root with the pinned Hugging Face snapshot cached:
    python experiments/decision_memory/dense/minilm.py
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoModel, AutoTokenizer


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 256
BATCH_SIZE = 32


def index_texts(rows):
    """Deduplicate model inputs while preserving each question's candidate positions."""
    ids, requests = {}, {}

    def intern(text):
        return ids.setdefault(text, len(ids))

    for row in rows:
        qid = row["question_id"]
        if qid in requests:
            raise ValueError(f"Duplicate question_id {qid!r}")
        query = intern(row["question"])
        sessions = [
            intern(" ".join(t["content"] for t in s if t["role"] == "user"))
            for s in row["haystack_sessions"]
        ]
        requests[qid] = (query, sessions)
    return list(ids), requests


@torch.inference_mode()
def encode(texts, device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model.eval().to(device)
    tokens = tokenizer(texts, truncation=True, max_length=MAX_LENGTH,
                       return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    summary = {
        "unique_texts": len(texts),
        "encoded_tokens": sum(map(len, tokens)),
        "texts_at_cap": sum(len(t) == MAX_LENGTH for t in tokens),
        "dimension": model.config.hidden_size,
    }
    print(json.dumps(summary), flush=True)
    embeddings = torch.empty(len(texts), model.config.hidden_size)
    start = time.monotonic()
    for offset in range(0, len(order), BATCH_SIZE):
        batch = order[offset:offset + BATCH_SIZE]
        inputs = tokenizer.pad({"input_ids": [tokens[i] for i in batch]},
                               return_tensors="pt", verbose=False).to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        embeddings[batch] = torch.nn.functional.normalize(pooled, dim=1).cpu()
        done = offset + len(batch)
        if done % 2048 == 0 or done == len(order):
            print(f"{done}/{len(order)} texts in {time.monotonic() - start:.1f}s", flush=True)
    return embeddings, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(".aris/longmemeval/longmemeval_s_cleaned.json"))
    parser.add_argument("--output", type=Path, default=Path(".aris/pilot35dense/scores.json"))
    args = parser.parse_args()
    raw = args.data.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    texts, requests = index_texts(json.loads(raw))
    del raw
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings, summary = encode(texts, device)
    scores = {
        qid: (embeddings[sessions] @ embeddings[query]).tolist()
        for qid, (query, sessions) in requests.items()
    }
    payload = json.dumps(scores, allow_nan=False).encode("utf-8")
    metadata = {
        **summary,
        "questions": len(requests),
        "sessions": sum(map(len, scores.values())),
        "input_sha256": digest,
        "scores_sha256": hashlib.sha256(payload).hexdigest(),
        "model": MODEL,
        "revision": REVISION,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": device,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    args.output.write_bytes(payload)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
