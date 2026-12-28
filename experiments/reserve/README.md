# Reproducing exact retrospective credit

[Research note](../../paper/reserve.md) · [Chinese report](../../docs/research/reserve/) · [Protocol](PLAN.md) · [Aggregates](results/)

## Inputs and commands

Run from the repository root. Follow the [streaming archive instructions](../intervals/) through the frozen encoder preparation and **experiments.intervals.run freeze**. Reuse the three byte-budget archives, header, speaker-aware record format, held-out dialogues and frozen vectors without changing the prior runs. No cross-encoder stage is necessary. The statistics environment used Python 3.14, NumPy 2.4.2 and SciPy 1.17.1. The figure used Matplotlib 3.10.8. Only the stand-alone combinatorial tests need no optional libraries. Stop at any failure.

~~~powershell
$env:PYTHONPATH='src'
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m experiments.reserve.check
python -B -m experiments.reserve.run freeze
python -B -m experiments.reserve.run grade
python -B -m experiments.reserve.audit
python -B -m experiments.reserve.shared
python -B -m experiments.reserve.logged
python -B -m experiments.reserve.minimum
python -B -m unittest discover -s tests -p 'test_reserve*.py'
python -B -m experiments.reserve.figure
~~~

New files are written under .aris/reserve55. Reports go into its reports subdirectory. The figure reads the published, aggregate JSON in this directory's results subdirectory. Serialized records and per-question shortlists remain local. Frozen manifests depend on platform arithmetic. The study plan is commit 2af618e and the initial implementation and manifest are 7c9dd8e. The last three diagnostics after audit were developed after seeing the primary result.

## What to compare

- [slots.py](slots.py) implements best-fit selection, an independent suffix-constraint selector, and the fixed-depth bound. [check.py](check.py) tests three binary quotas, length-five streams, deletion sets of sizes zero to two and all layouts. It separately enumerates arrival permutations for one backup per tier, constructs witnesses at quotas 0–2, and tests same-winner byte separation with integer payloads.
- [writer.py](writer.py) reconstructs all scores from stored bytes. Original turn numbers stay fixed across deletions. A 1,024-byte header stores the linear head, mode, ceilings, counts and visible record count. A temporary decoded pool lives for one session. The fourteen policy variants reuse the previous reader. The two fresh byte controls are asserted to match their previous record sets. The earlier archives supply the other baseline stores.
- [learn.py](learn.py) applies one update under fixed logged policies. Every outer training set has nine inner logs with eight training dialogues each. The held-out objects in the training call are blank. Game scores on the old data are an evaluation shortcut for a fixed reader. Whenever a reference is missing, complete retrieval fails. Whenever all are present, only comparisons among records in the counterfactual read set can affect success. No historical index is used to choose the replacement. A version using a single scalar feedback signal has not been tested.
- [run.py](run.py) freezes the stores and first ten picks before grading the first five with the pinned LoCoMo recall function. In archive*.json, base is the unchanged nested head and learn uses the residual from real successors. The raw, cite, A, C and shapley keys refer to the prior study. In particular C is the previous pair writer. The new proposal C is named learn. The gain and loss fields compare to cite. The paired repairs and harms per fold and primary test compare learn with base. In the zero control the logger is unchanged and only the final residual fit starts from zero without adding the old weights.
- [audit.py](audit.py) verifies all single deletions at each prefix against a full scan, justified by path independence. It also checks all slot changes of −1, 0, or +1 per tier with unchanged slot count, nonincreasing bytes, positive change somewhere, and sufficient fixed depth one. Two reserves and a second greedy basis here use the same visible layout for diagnostic comparisons. The two control in archive*.json instead shrinks visible slots to pay for two reserves in the worst case. For ordinary packing we rerun every actual session boundary. The need_bytes field counts the union of extra records across replay outputs. It does not pay to encode the alternative mappings.
- [shared.py](shared.py) attributes the difference between erasure and replacement. [logged.py](logged.py) repeats the decomposition on all training logs. Unique counts in the latter repeat dialogues across training folds. [union.py](union.py) gives the exact menu test and small-instance worst-case dynamic program. [minimum.py](minimum.py) rebuilds compact byte states without historical access and checks the deletion union at every prefix against replay. For the expanded menu it also compares the closed-form union to explicit alternate layouts. In minimum.json the prefix sums repeat the contents of successive archives.

## Scope

LoCoMo is a public benchmark. Our budgeted streaming protocol and writers are experimental. No win over a published memory agent is implied. The upper bounds rely on deterministic immutable priorities and costs. The optimal independent payload calculation excludes public keys, predictable headers and scratch space. The measured serialized states pay for metadata. Exact replay from the archive is conditional on the observed input stream continuing unchanged. No counterfactual policy controls future user messages.
