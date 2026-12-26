# Protecting a decision difference at a compression boundary

[Research plan](../../docs/research.md) · [Model and proof](METHOD.md)

This is a finite demonstration. The main empirical result favors logging
short paths when the budget permits. No LLM or external service was used.

From the repository root on Python 3.11+ run

```sh
python experiments/protection/compile_checks.py
python experiments/protection/interrupted.py
python experiments/protection/audit.py
python -m pip install -e ".[studies]"
python experiments/protection/stress.py
python -m unittest discover -s tests -v
```

## Task

Each draft disagrees with a sandbox on one of four role permissions.
The index is the event. In the simulator a hidden role starts at 0 and is
updated by applying permutation (0,2,1,3), adding the event and reducing
modulo four. A role below two calls for the positive binding. An independent
late swap of target names affects both the selected and correct action,
so it cancels from correctness. This renaming is not a reasoning benchmark.
The learner sees returns, not hidden roles. Calibration uses lengths 1–3.
Evaluation propagates the full joint distribution at lengths 4, 8 and 16,
without treating the number of possible histories as independent trials.
Only the horizon is held out. All main evaluations use the same rule.

## Results and failures

- **compile_checks.py** runs the unrestricted sign-product experiment
  at seed 17. At 1,024 samples per arm (172,032 jobs) it abstains. At
  4,096 (688,128 jobs) it learns a four-state checker. The simultaneous
  95% radius is 0.35619. Shuffling returns within length blocks deployment
  at both sizes. The accepted program succeeds on all three held-out lengths,
  against 50% for choosing by the last event. Logging the path and action in
  the deterministic setting also reaches 100% with 3,072 jobs. These two
  runs do not estimate a minimum sample requirement.
- Changing the permutation to identity at length 8 reduces that learned
  program to 50.390625%. The last-event rule succeeds and the program fails
  on 24.8046875% of all paired paths. That fraction defines negative transfer.
- **audit.py** tests all 24 permutations given exact short effect tables.
  For each of five entry states (including start) and four events, it
  proposes the correct code and a code with only the future bit flipped.
  All 480 planted errors are rejected and all 480 untouched proposals pass.
  This is a consistency test. A fifth state invisible at lengths 1–3 causes
  16 disagreements at length 4.
- **interrupted.py** checks all restart schedules through length 3, exact
  incidence counts, and population inversion. Including a default group
  requires 5, 21 and 85 arms. The centered information bounds are 1/16,
  1/320 and 1/5,376 per intervention. These are algebraic calculations.
- **stress.py** uses seeds 0–31, with 262,144 simulated jobs per length per
  seed (786,432 total per method per condition per seed). It samples aggregate
  binomial counts from the exact arm distributions, without running that
  many agent sessions. Online trial IDs have their exogenous-stop law.
  Static allocation knows the end time and balances arm counts. Direct
  logging uses the same online assignment law and observes the path and
  actual binding. Default-only jobs have probability 0.1 for online designs.
  Each path has alternative probability 0.9/4 over plans. A simultaneous
  95% Hoeffding sign gate over 84 estimates is required for each run. A
  rejected program falls back to the last-event rule on uniform length 16.

| Calibration | Method | Accepted / 32 | Effect RMSE | Success incl. fallback |
|---|---|---:|---:|---:|
| Uniform | Online | 21 | 0.13101 | 82.81% |
| Uniform | Static | 26 | 0.13172 | 90.63% |
| Uniform | Direct | 32 | 0 | 100% |
| 10% reward flips | Online / static | 0 / 0 | 0.13194 / 0.13150 | 50% / 50% |
| 10% reward flips | Direct | 32 | 0.00996 | 100% |
| First event 0 has mass 0.7 | Online / static | 0 / 0 | 1.04336 / 1.04773 | 50% / 50% |
| First event 0 has mass 0.7 | Direct | 32 | 0 | 100% |

RMSE is against the unweighted true contrast, aggregated over all calibration
paths and seeds. Under skew the indirect estimand is frequency-weighted.
Identical marginal results for online and static trials are not guaranteed
at finite sample size. The table is descriptive.

## Resource accounting

The following is a packed logical budget, not Python process memory.
At length at most 3 the direct path and action need 7 bits, before length
metadata. In the repeated study, send the combined path-and-arm index
(168 options) or effective plan-and-length index (111 options). Both fit
one byte, plus the reward bit. An online plan through step 3 has up to
101 schedules including the default. Its ID and two-bit live register
need 9 bits before framing. Direct logging under this assignment adds up to
6 path bits. The two fit the same two-byte live cap given a public clock.
The sign-product assay instead uses one running sign plus its preset arm ID.

Two uint32 counters per cell use 888 bytes for the online or static design,
1,344 bytes for direct logging. A common 1,344-byte statistics cap permits
both. The deployed lookup table needs 20 two-bit entries plus a two-bit
challenge, or six packed bytes, with the readout given by the low bit.
There is one two-bit live code, two local set queries per normal rewrite
and an optional consistency test. Tables, sandbox, sampling and inversion
use additional working memory. No process-level peak resource parity or
fixed-total-byte result on an agent is claimed. A full path table grows
exponentially with calibration length for all three estimators.
