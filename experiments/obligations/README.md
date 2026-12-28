# Reproducing the single-handoff experiment

[Protocol](PLAN.md) · [Research note](../../docs/research/obligations/) · [English draft](../../paper/obligations.md)

Run from the repository root with Python 3.11 or newer. The public results, including the midpoint programs, are sufficient for the standard-library audits.

~~~sh
python -B -S -m experiments.obligations.certify
python -B -S -m experiments.obligations.audit
python -B -S -m experiments.obligations.replay_bound
python -B -S -m unittest discover -s tests -p "test_obligation*.py"
~~~

- [certify.py](certify.py) reconstructs both prefixes and checks every feasible coloring in the five primary columns, all conflicting clique lower bounds, and the remaining cases by exhaustive first-action covers or backtracking. It does not depend on an UNSAT log or a SAT installation. It shares the blocked-subset predicate with the compiler. [reference.py](reference.py) is a separate small conditional planner that admits uninformative actions too. The tests compare both on 20,854 sets of up to four rows over three actions with binary replies, including unequal sizes for this test of feasibility alone.
- [audit.py](audit.py) starts a new Python interpreter with the worker table for each prefix after seven moves. It sends only the new code (one byte, at most eight distinct values) and post-handoff replies. It also exhausts all pair-compatible partitions into at most three messages at depth 3 of the optimal prefix, after quotienting color permutations. The three counts are 1,458, 174 and zero. Do not run these checks with Python assertions disabled.

## Full recomputation

The recorded run used CPython 3.14, NumPy 2.4.2, POPGym 1.0.7, Gymnasium 1.2.2 and python-sat 1.9.dev27 with MiniSat22. Install in a separate environment. Matplotlib is only used for the figure.

~~~sh
python -m pip install "numpy==2.4.2" "popgym==1.0.7" "gymnasium==1.2.2" "python-sat==1.9.dev27" "matplotlib>=3.10"
python -B -m experiments.obligations.run
python -B -m experiments.obligations.replay
python -B -m experiments.obligations.figure
python -B -m unittest discover -s tests -p "test_obligation*.py"
~~~

The runner supports `--out PATH`. It uses the checked-in [teacher aggregates](results/teacher.json). To regenerate the aggregates separately, download POPGym.zip from [the exact archive revision](https://huggingface.co/datasets/avanturist/popgym-datasets-48-tasks/tree/ac02ef4f11cf3797689aeb760da271ea94f3df71), then run `python -B -m experiments.obligations.teacher --archive PATH_TO_ZIP` before the other commands. The archive is excluded from Git. [teacher.py](teacher.py) verifies SHA-256 and loads NumPy records without pickle. It uses only the first 14 steps to construct the compatibility groups used for the main replay bounds. It checks the archived fifteenth action separately.

## Reading the outputs

The separate [midpoint replay study](results/replay.json) follows the manuscript review. It maximizes the number of original winning action strings reproduced exactly, with no reward for alternative successful orders. An initial exploratory recursion omitted the first reply in the branch limits. Its numbers were discarded. The corrected [compiler](replay.py) retains the first response, and [replay_bound.py](replay_bound.py) verifies the tight eight-message bounds independently of PySAT. The field “upper” in the JSON is the initial relaxation giving the writer the true world. For the optimal prefix this relaxation needs the one-entry correction explained in the [draft](../../paper/obligations.md).

- [bounds.csv](results/bounds.csv) contains 13 handoff depths per prefix. Each count and its lower bound coincide. A dash under “silent” means some identical public history covers distinct obligations and no message length suffices if all later responses are ignored. “next” requires only a universally legal initial move per group. “pairs” checks pairs of histories, each representing all its protected rows. Both are necessary-condition relaxations. “triples” counts sets of three histories passing all pair tests. “blocked” counts those failing joint feasibility. Counts overlap across cuts.
- [proofs.json](results/proofs.json) stores colorings in lexicographic transcript order, cliques, solver summaries, small exact checks and archive bounds. Reconstruct rows with [game.cut](game.py). For every trial, [compiler.py](compiler.py) caps the solver at 100,000 conflicts or 1,500 proposals. An incomplete search is reported as an interval. Across two local recomputations the five-criterion search, triple census and small checks together took roughly 0.01 to 1.84 seconds per cut, excluding deployment. Timings vary with hardware.
- [policies.csv](results/policies.csv) has 728 rows, each evaluating all 120 boards. Success masks use bit i for the i-th pair in lexicographic order, starting at zero. “fixed” in the policy column means preserving the original action order of protected rows. The numeric column “fixed” counts rescued losses relative to that full planner. “lost” counts lost wins. “protected” counts promised successes and may be smaller than actual successes. “silent_upper” allows a writer that sees the hidden layout to send one of K fixed suffixes. All totals include episodes ending before handoff.
- If full protection exceeds a budget, [limited](pack.py) processes whole histories by descending protected size, breaking ties by transcript. It tries all occupied bins and one fresh bin when allowed. Within a history it greedily appends compatible worlds in board order. The bin retaining the most new worlds wins, with lowest index breaking ties. A history receives exactly one code. This heuristic does not give a maximum-success theorem. Different solution orders may give different incumbents. The greedy and optimized variants share the same fallback.
- [machines.json](results/machines.json) contains the two adaptive midpoint programs for K=8. Nodes occupy seven bytes, one unsigned action and three little-endian unsigned 16-bit pointers. Writer entry and worker roots are separately charged. At handoff the writer's high-bit tag is stripped. The reader needs a current pointer after decoding. Neither evaluation state nor the working storage of the offline solver is a transmitted field. [native.py](native.py) caches identical complete native replays. It still compares every submitted return and completion indicator. The CSV covers 954,254 simulated steps including reused sequences.
