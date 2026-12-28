"""Post hoc input-matched control. No fine-tuning or evidence labels."""
from time import perf_counter
import numpy as np

from .features import BASE, ROOT, owners
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum


def pairs():
    packets = read(BASE/"packets.json", read(BASE/"encoding.json")["files"]["packets.json"])
    pools = read(BASE/"pool.json", read(BASE/"pool_stats.json")["digest"])["train"]
    j = 0
    for group, speakers in zip(packets["train"], owners(), strict=True):
        if [t for _, t in speakers] != group["docs"]:
            raise ValueError("owner alignment")
        for q in group["queries"]:
            for key in pools[j]["pool"]:
                speaker, text = speakers[key]
                yield q, f"{speaker}: {text}"
            j += 1
    if j != 1527:
        raise ValueError("unexpected cohort")


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from experiments.delivery_credit.cross import MODEL, EXPECTED, REVISION
    for name, digest in EXPECTED.items():
        if checksum(MODEL/name) != digest:
            raise ValueError("changed encoder weights or config")
    torch.set_num_threads(7)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True).eval()
    lookup = {}
    positions = [lookup.setdefault(pair,len(lookup)) for pair in pairs()]
    items = list(lookup)
    sequences = []
    for first in range(0,len(items),2048):
        batch = tokenizer(items[first:first+2048], truncation=True, max_length=512,
                          return_attention_mask=False, return_token_type_ids=True)
        sequences.extend(dict(input_ids=i,token_type_ids=t) for i,t in
                         zip(batch["input_ids"],batch["token_type_ids"],strict=True))
    lengths = np.asarray([len(row["input_ids"]) for row in sequences])
    order = np.argsort(lengths,kind="stable")
    out = np.empty(len(items),np.float32)
    ROOT.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        for j in range(0,len(order),96):
            idx = order[j:j+96]
            inputs = tokenizer.pad([sequences[i] for i in idx],return_tensors="pt")
            out[idx] = model(**inputs).logits[:,0].numpy()
            if j % 9600 == 0:
                print(j, len(order), round(perf_counter()-start,1),flush=True)
    if not np.all(np.isfinite(out)):
        raise ValueError("nonfinite named scores")
    np.save(ROOT/"named.npy", out[positions].reshape(-1,50), allow_pickle=False)
    stats = dict(revision=REVISION, pairs=len(positions), distinct=len(order),
                 tokens=int(lengths.sum()), cap=int((lengths==512).sum()),
                 digest=checksum(ROOT/"named.npy"), seconds=perf_counter()-start)
    save(ROOT/"named.json",stats)
    print(stats)


if __name__ == "__main__":
    main()
