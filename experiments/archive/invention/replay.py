"""Replay archived experiments in a fresh workspace, with their input generators."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODULES = ("branch", "generator")
EXPERIMENTS = (
    "coverage", "receipt-check", "transfer-case", "pilot", "invention", "cut_test",
    "semantic", "shadow", "tilt", "general", "zones",
    "carrier", "carrier-depth", "carrier-rate",
    "branch-audit", "branch-orbits", "branch-repair", "branch-sql", "branch-width",
    "endogenous-cube", "endogenous-generic", "endogenous-layout", "endogenous-learn",
    "endogenous-mix", "endogenous-sql",
    "upgrade-active", "upgrade-live", "upgrade-search", "upgrade-universal",
    "migration-tests",
    "transport-choice", "transport-cycle", "transport-cycle-even", "transport-cycle0",
    "transport-demo", "transport-discover", "transport-layer", "transport-math",
    "transport-moment", "transport-opt", "transport-paired", "transport-recheck",
    "transport-soft", "progress-decide", "progress-small",
    "pool-adapt", "pool-anon", "pool-cancel", "pool-chain", "pool-check",
    "pool-continual", "pool-direct", "pool-field", "pool-grow", "pool-live",
    "pool-policy", "pool-retry", "pool-stress",
)
INPUTS = {
    "migration-tests": "upgrade-search",
    "transport-choice": "transport-paired",
    "progress-decide": "transport-paired",
}
SMOKE = ("receipt-check", "transport-math")


def schedule(names):
    """Build each input once, before all its consumers."""
    sequence = []
    for name in names:
        if name not in EXPERIMENTS:
            raise ValueError(f"unknown experiment {name!r}. See --list")
        if name in INPUTS and INPUTS[name] not in sequence:
            sequence.append(INPUTS[name])
        if name not in sequence:
            sequence.append(name)
    return sequence


def replay(names, output, verbose):
    """Run only known scripts, without reusing JSON from earlier invocations."""
    if output:
        output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)  # Assertions are part of these experiments.
    env.pop("PYTHONPATH", None)
    env["PYTHONHASHSEED"] = "0"
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"

    with tempfile.TemporaryDirectory(prefix="agentmem-") as tmp:
        work = Path(tmp)
        for name in (*MODULES, *EXPERIMENTS):
            shutil.copyfile(HERE / f"{name}.py", work / f"{name}.py")
        for name in names:
            print(f"Running {name}", flush=True)
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", f"{name}.py"],
                cwd=work,
                env=env,
                check=True,
                stdout=None if verbose else subprocess.DEVNULL,
            )
            result = work / f"{name}.json"
            json.loads(result.read_text(encoding="utf-8"))
            if output:
                shutil.copyfile(result, output / result.name)
                if name == "cut_test":
                    shutil.copyfile(work / "cut_test.md", output / "cut_test.md")
            print(f"OK {result.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="experiment names without .py")
    parser.add_argument("--out", type=Path, help="new directory for all generated files")
    parser.add_argument("--verbose", action="store_true", help="show experiment stdout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list available experiments")
    mode.add_argument("--all", action="store_true", help="run every experiment (slow)")
    args = parser.parse_args()
    if args.names and (args.all or args.list):
        parser.error("use explicit names or a mode, not both")
    if args.list:
        print("\n".join(EXPERIMENTS))
        return
    try:
        names = schedule(EXPERIMENTS if args.all else args.names or SMOKE)
        replay(names, args.out, args.verbose)
    except FileExistsError:
        parser.error(f"output path already exists: {args.out}")
    except (ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
