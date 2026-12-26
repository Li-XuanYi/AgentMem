# Memory and credit experiments

This snapshot keeps 58 executable studies and the two local modules
`branch.py` and `generator.py`. The scripts examine which delayed decisions can
be supported after a task's raw history is gone. They use different information
budgets and simulators. Compare variants within a study, and check each
script's assumptions before comparing results across studies.

## Run from the repository root

Python 3.11 or newer is sufficient for the standard-library smoke checks.

```sh
python experiments/archive/invention/replay.py --list
python experiments/archive/invention/replay.py
```

The default checks run `receipt-check` and `transport-math`. The runner copies
the archived sources to a fresh temporary directory, uses one subprocess per
study, and parses each generated JSON file. Add `--verbose` for the scripts'
standard output. To keep results, pass a **new** directory with `--out`.
Without that flag the temporary results are discarded.

For all studies, use a virtual environment with NumPy, SciPy, scikit-learn
and tzdata. The following packages were used for the migration checks on
Windows with CPython 3.14.0.

```sh
python -m pip install numpy==2.4.2 scipy==1.17.1 scikit-learn==1.8.0 tzdata==2025.3
python experiments/archive/invention/replay.py pilot branch-sql endogenous-learn --out outputs/invention-pilot
python experiments/archive/invention/replay.py migration-tests --out outputs/invention-migration
python experiments/archive/invention/replay.py transport-choice progress-decide --out outputs/invention-transport
python experiments/archive/invention/replay.py pool-check pool-live --out outputs/invention-pool
```

To run the entire archive, use `--all --out outputs/invention-full`. This runs
the full searches, optimizers, simulations and long-stream checks, and can
take substantial time. The first failing study stops the batch. Completed
results already copied to the requested output directory remain available.

## Find a study

| Group | What is tested | Example entry points |
| --- | --- | --- |
| Early probes (11) | Anonymous feedback, held-out tasks, state erasure, response coverage | `pilot`, `invention`, `cut_test`, `semantic`, `zones` |
| Carrier (3) | Write rules that preserve prior readouts and support later probes | `carrier`, `carrier-rate` |
| Branch (5) | Learning from comparisons of branches with a shared start | `branch-orbits`, `branch-sql`, `branch-repair` |
| Endogenous (6) | How a discovered class changes the next credit experiment | `endogenous-learn`, `endogenous-sql` |
| Upgrade and migration (5) | Reinterpreting stored histories after a program changes | `upgrade-search`, `migration-tests`, `upgrade-live` |
| Transport and progress (15) | Estimation and decisions under alternative observation schedules | `transport-demo`, `transport-paired`, `progress-decide` |
| Pool (13) | Joint decisions, discovery and replay under finite memory | `pool-check`, `pool-chain`, `pool-continual`, `pool-live` |

## Inputs and limits

- The runner rebuilds `upgrade-search.json` before `migration-tests` and
  `transport-paired.json` before `transport-choice` or `progress-decide`.
  Each dependency runs once per invocation. The output directory receives
  the dependency files too. Direct runs write JSON next to the scripts and
  require these inputs to be generated there first. `cut_test` also writes
  a Markdown summary. Keep Python assertions enabled for direct runs.
- The digits examples use scikit-learn's bundled dataset. For direct use
  of `transport-demo.py`, an explicit path to `digits.csv.gz` can replace
  automatic lookup in the active Python environment. The time-zone examples
  use the installed tzdata package. SQLite runs in memory. No online services
  or model credentials are required.
- The runner fixes the Python hash seed and limits common math thread pools
  to one thread. Wall-clock timings, package metadata, numerical rounding
  and solver tie-breaking can vary. A successful replay checks execution,
  assertions and output parsing. It does not establish generalization to
  open-ended agent tasks. Hidden state and complete replays are available to
  some simulation evaluators. Consult the script for the learner's actual inputs.
