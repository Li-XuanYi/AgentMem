"""Diagnostic, not an RSS measurement. Trace one plan construction at a time."""
import gc
import platform
from statistics import median
import tracemalloc

from experiments.errands.progress import Program, decode_stages

from .plans import select
from .run import OUT, save
from .storage import SHAPES, machine
from .verify import patterns


def peak(task, state, mode):
    gc.collect(0)
    tracemalloc.start()
    try:
        chosen = select(task, state, mode)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def main():
    sizes = {"ledger": [], "promise": []}
    for widths in SHAPES:
        for targets in patterns(sum(widths)):
            task = Program(decode_stages(widths), targets)
            for state in machine(task, "ledger")[1]:
                for mode in sizes:
                    sizes[mode].append(peak(task, state, mode))
    info = {key: dict(n=len(x), median=median(x), maximum=max(x)) for key,x in sizes.items()}
    info["python"] = platform.python_version()
    info["system"] = platform.system()
    print(info)
    save(OUT / "workspace.json", info, 2)


if __name__ == "__main__":
    main()
