"""Offline memoization of independent calls, without access to the test labels."""
from pathlib import Path
from time import perf_counter
import numpy as np

from experiments.onebit.features import owners
from experiments.fragment_index.data import save
from experiments.fragment_index.run import checksum

ROOT = Path(".aris/intervals54")


def main():
    import torch
    from experiments.decision_memory.dense import minilm
    start = perf_counter()
    docs = [f"{s}: {t}" for dialog in owners() for s,t in dialog]
    torch.set_num_threads(7)
    minilm.BATCH_SIZE = 96
    vectors,meta = minilm.encode(docs,torch.device("cpu"))
    ROOT.mkdir(parents=True,exist_ok=True)
    np.save(ROOT/"named.npy",vectors.numpy(),allow_pickle=False)
    save(ROOT/"dense.json",dict(model=minilm.MODEL,revision=minilm.REVISION,
                                digest=checksum(ROOT/"named.npy"),count=len(docs),
                                seconds=perf_counter()-start,**meta))


if __name__=="__main__":
    main()
