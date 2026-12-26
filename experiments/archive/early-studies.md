# Earlier experiments

These studies examine when an agent can recover credit for a past write after
its memory has changed. They include finite constructions, generated task
streams, SQLite examples, and small supervised-learning pilots. Their budgets
count different resources, so compare methods within each study.

## Run from the repository root

Use a Python 3.11+ virtual environment with assertions enabled. The complete
suite uses NumPy, SciPy, scikit-learn, and tzdata. The following commands use
the package versions tested on CPython 3.14. Other Python versions may need
different compatible releases.

```sh
python -m pip install numpy==2.4.2 scipy==1.17.1 scikit-learn==1.8.0 tzdata==2025.3
python experiments/archive/run_early.py --list
python experiments/archive/run_early.py --smoke
python experiments/archive/run_early.py --show cross-task-credit/long_delay.py
python experiments/archive/run_early.py --show coevolution/layout/topology.py
```

The runner stages 52 programs, 3 helper modules and one numeric fixture in a
temporary directory. It launches each selected program in a fresh process,
prints completion status to stderr, and discards generated files at exit.
Use `--show` for program stdout. Use `--all` only for a long run. The eight
smoke checks exercise one program per directory. A pass indicates successful
execution and any built-in assertions, with no independent replication of the
scientific claims implied.

| Directory | Question | Example |
| --- | --- | --- |
| `microstudy` | Can old routing code distinguish changes on a new request? | `nearest.py` |
| `general-memory` | Which read windows are needed to answer a later query? | `pilot.py` |
| `cross-task-credit` | Can a late score still identify a rare early write? | `long_delay.py` |
| `credit-protection` | Which signed measurements survive a change of memory structure? | `frontier.py` |
| `memory-repartition` | Can a new grouping recover past scores after a collector exits? | `isolation.py` |
| `coevolution` | Which late credit rules remain compatible across histories? | `paired.py` |
| `coevolution/layout` | How do record layouts constrain future updates? | `topology.py` |
| `coevolution/transfer` | When can an earlier measurement support newly chosen reads? | `certificates.py` |

## Inputs and reproducibility

- The runner schedules `microstudy/run.py` before `nearest.py`. It executes
  only the included toy callbacks and generates local CSV and JSONL fixtures.
- For `cross-task-credit/mask_transfer.py`, the runner first executes
  `stateful.py` and `matched.py` in that order. Both now save UTF-8 JSON
  beside the scripts as well as printing it. The streams use the Digits, Wine
  and Iris datasets bundled with scikit-learn. The full training chain can
  take several minutes.
- [incidence.json](coevolution/layout/incidence.json) freezes three public
  arXiv result sets with 18, 18 and 76 rows, covering 95 distinct paper IDs.
  The two maps contain integer indices for author strings and title terms.
  Equal author strings are treated as identical without identity resolution.
  No author names, titles, or retrieval logs are needed to run the solver.
  The optional historical preprocessing step `topology.py --freeze INPUT_ROOT`
  requires the original retrieval exports, which are excluded. It replaces
  the fixture, so use a separate copy for that step.
- To keep full generated files, copy the study directory and invoke scripts
  there directly, in dependency order. Some studies write JSON next to their
  source, while others print summaries only. Direct runs may replace earlier
  outputs. Do not disable Python assertions.
- The calendar results depend on the installed time-zone database. Some
  audits draw fresh randomness via `SystemRandom`. MILP jobs use wall-clock
  limits and may fail on slower machines. The archive does not call model
  services or require credentials.
