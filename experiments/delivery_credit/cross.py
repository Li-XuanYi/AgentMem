"""Frozen MS MARCO reranker shared by every learned method."""
from time import perf_counter
import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .inputs import ROOT, queries
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum

MODEL = ROOT/"msmarco"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
EXPECTED = {
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
}


def pairs():
    packets = read(ROOT/"packets.json", read(ROOT/"encoding.json")["files"]["packets.json"])
    pools = read(ROOT/"pool.json", read(ROOT/"pool_stats.json")["digest"])
    result, sizes = [], {}
    for name, groups in packets.items():
        start = len(result)
        for (_, _, q, group), row in zip(queries({name:groups}), pools[name], strict=True):
            result.extend((q, group["docs"][i]) for i in row["pool"])
        sizes[name] = len(result)-start
    return result, sizes


@torch.inference_mode()
def main():
    for name, digest in EXPECTED.items():
        if checksum(MODEL/name) != digest:
            raise ValueError("unexpected cross-encoder file: "+name)
    start = perf_counter()
    torch.set_num_threads(7)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True).eval()
    if model.config.num_hidden_layers != 6:
        raise ValueError("unexpected number of layers")
    pairs_in, sizes = pairs()
    keys = {}
    ids = [keys.setdefault(p, len(keys)) for p in pairs_in]
    unique = list(keys)
    print("ordered pairs", sizes, "distinct", len(keys), flush=True)
    # Tokenize in groups to avoid keeping the Rust tokenizer's full metadata.
    rows = []
    for offset in range(0, len(keys), 2048):
        batch = tokenizer(unique[offset:offset+2048], truncation=True, max_length=512,
                          return_attention_mask=False, return_token_type_ids=True)
        rows.extend(dict(input_ids=x, token_type_ids=y) for x,y in
                    zip(batch["input_ids"], batch["token_type_ids"], strict=True))
    lengths = np.array([len(r["input_ids"]) for r in rows])
    order = np.argsort(lengths, kind="stable")
    print("cross tokens", lengths.sum(), "max", max(lengths), flush=True)
    values = np.empty(len(rows), dtype=np.float32)
    done = checkpoint = 0
    while done < len(order):
        batch_size = 96 if lengths[order[done]] < 192 else 32
        items = order[done:done+batch_size]
        padded = tokenizer.pad([rows[i] for i in items], return_tensors="pt")
        values[items] = model(**padded).logits[:, 0].numpy()
        done += len(items)
        if done - checkpoint >= 6000 or done == len(rows):
            print(f"{done}/{len(order)} cross-pairs after {perf_counter()-start:.1f}s", flush=True)
            checkpoint = done
    if not np.isfinite(values).all():
        raise ValueError("nonfinite logits")
    np.save(ROOT/"cross.npy", values[ids], allow_pickle=False)
    save(ROOT/"cross_stats.json", dict(revision=REVISION, files=EXPECTED, pair_counts=sizes,
         unique=len(rows), encoded_tokens=int(lengths.sum()), at_cap=int((lengths==512).sum()),
         seconds=perf_counter()-start, transformers=transformers.__version__, torch=torch.__version__,
         digest=checksum(ROOT/"cross.npy")))


if __name__ == "__main__":
    main()
