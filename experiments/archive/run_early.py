"""Run archived studies on temporary copies, preserving their sibling imports."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parent
PROGRAMS = {
    "microstudy": "contrast run nearest unseen_requests",
    "general-memory": "availability pilot sanity timing witness",
    "cross-task-credit": (
        "anytime cap_credit credit_path decision decision_transfer law_check long_delay "
        "mask_memory stateful matched mask_transfer transfer"
    ),
    "credit-protection": "closed edits frontier stress study",
    "memory-repartition": (
        "archive audit boundary digits_stream growth isolation reconfigure ring routing"
    ),
    "coevolution": "envelope intervals loop paired quotient stream",
    "coevolution/layout": "blocks topology",
    "coevolution/transfer": "anytime certificates dynamic events grow history route switch verify",
}
ENTRIES = tuple(
    f"{directory}/{name}.py"
    for directory, names in PROGRAMS.items()
    for name in names.split()
)
EXTRA_FILES = (
    "coevolution/transfer/graphs.py",
    "credit-protection/credit.py",
    "credit-protection/residual.py",
    "coevolution/layout/incidence.json",
)
PREREQUISITES = {
    "microstudy/nearest.py": "microstudy/run.py",
    "cross-task-credit/matched.py": "cross-task-credit/stateful.py",
    "cross-task-credit/mask_transfer.py": "cross-task-credit/matched.py",
}
SMOKE = (
    "microstudy/contrast.py",
    "general-memory/pilot.py",
    "cross-task-credit/long_delay.py",
    "credit-protection/frontier.py",
    "memory-repartition/boundary.py",
    "coevolution/paired.py",
    "coevolution/layout/blocks.py",
    "coevolution/transfer/certificates.py",
)


def schedule(selected):
    """Emit prerequisites first, running each program at most once."""
    order = {}
    for job in selected:
        if job in PREREQUISITES:
            order.update(dict.fromkeys(schedule([PREREQUISITES[job]])))
        order[job] = None
    return tuple(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list", action="store_true", help="list valid program names")
    actions.add_argument("--smoke", action="store_true", help="one program per directory")
    actions.add_argument("--all", action="store_true", help="run all studies, including slow jobs")
    parser.add_argument("--show", action="store_true", help="emit each program's stdout")
    parser.add_argument("programs", nargs="*", metavar="GROUP/NAME.py")
    args = parser.parse_args()
    if args.programs and (args.list or args.smoke or args.all):
        parser.error("choose a named set or individual programs")
    if args.list:
        print(*ENTRIES, sep="\n")
        return
    for name in args.programs:
        if name not in ENTRIES:
            parser.error(f"unknown program {name!r}, see --list")
    if not (args.all or args.smoke or args.programs):
        parser.error("specify --list, --smoke, --all or at least one program")
    jobs = schedule(ENTRIES if args.all else SMOKE if args.smoke else args.programs)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in ("PYTHONOPTIMIZE", "PYTHONPATH", "PYTHONSAFEPATH"):
        env.pop(name, None)
    with TemporaryDirectory(prefix="early-") as tmp:
        root = Path(tmp)
        for name in ENTRIES + EXTRA_FILES:
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        for name in jobs:
            start = monotonic()
            process = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", name],
                cwd=root,
                env=env,
                stdout=None if args.show else subprocess.DEVNULL,
            )
            if process.returncode:
                raise SystemExit(f"{name} failed with exit code {process.returncode}")
            print(f"PASS {name} ({monotonic() - start:.2f}s)", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
