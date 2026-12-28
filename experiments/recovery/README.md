# Binary feedback in CountRecallEasy

[Research note and proof](../../paper/feedback-counting.md) · [中文报告](../../docs/research/recovery/) · [Exchange protocol](PLAN.md) · [Constructive follow-up](M3.md)

## Reproduction

We used Python 3.14 with [POPGym 1.0.7](https://pypi.org/project/popgym/1.0.7/), Gymnasium 1.2.2 and NumPy 2.4.2. Only the figure requires Matplotlib. Use an isolated environment, keep assertions enabled and run in this order from the repository root. The commands rebuild the tracked data. The last command works with just the standard library and the frozen files. Both native runners have a `--smoke` option for a separate eight-seed check that does not overwrite any results.

~~~powershell
python -m pip install popgym==1.0.7 gymnasium==1.2.2 numpy==2.4.2 matplotlib==3.10.8
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.recovery.tiny
python -B -m experiments.recovery.study
python -B -m experiments.recovery.native --jobs 6
python -B -m experiments.recovery.blind
python -B -m experiments.recovery.reentry
python -B -m experiments.recovery.tradeoff
python -B -m experiments.recovery.reentry_native --jobs 6
python -B -m experiments.recovery.figure
python -B -m unittest discover -s tests -p test_recovery.py
~~~

## What is frozen

- The [first protocol](PLAN.md) was committed at 2402dc0. The 8-bit tables, [native runner](native.py) and first evaluation code were committed at 529ec77. The first sample is seeds 610000–614095. Each of the 12 controllers runs separately on the same 4,096 episodes. The three primary paired tests tied identically. [Per-episode counts](results/native.csv) and [paired results](results/native.json) include failures.
- The [second protocol](M3.md), first results and blind bound were committed at d44c057. After the first study and a preliminary check of the endpoint condition we built [reentry.py](reentry.py). It freezes new tables at 7, 8 and 9 bits, committed at dcc48da before scoring seeds 620000–624095. The [new evaluation script](reentry_native.py) was present locally at evaluation and added to Git later. The [summary](results/reentry_native.json) lists the exact table digests. The [wide CSV](results/reentry_native.csv) has one row per seed with total correct and first error per policy and budget. Zero denotes an error-free episode. Each of six controllers runs in each of three budgets. The 73,728 replays are paired, with 4,096 distinct seeds.
- The [objective-conflict calculation](tradeoff.py) is an additional exact analysis of the same population after observing the conflicting scores. It enumerates all optimal cutoff ties and counts surviving strings with a second implementation. No new seeds enter this calculation.

## State and cost

Each state has two rows, indexed by the public value. Each row gives answers to queries zero and one, then the destinations on success and failure. A query and an answer are complements in this problem. The runner uses only the state and current observation to pick an action, then uses the reward sign to pick the next state. The task resets the state to zero. There is no persistent clock, previous action, previous reward, running score or query history available in addition to this address. The runner's verification counters and logs never feed back into the policy. Model knowledge includes the balanced population and horizon. The full graph is read-only.

| Logical address bits | Allocated addresses | Actual table payload | Packed size if both answers take 5 bits |
|---:|---:|---:|---:|
| 7 | 128 | 1,024 bytes | 768 bytes |
| 8 | 256 | 2,048 bytes | 1,664 bytes |
| 9 | 512 | 6,144 bytes | 3,584 bytes |

The third column counts the arrays used in the native runner. The Python integer holding the address and interpreter overhead are not physical bits of RAM equal to the logical address budget. The fourth column is a potential encoding. The stored address itself needs one additional logical register of 7, 8 or 9 bits respectively. During each action the runner uses a row index, current observation, chosen action and feedback, all transient. Offline arrays, graph enumeration and sorting do not run in the deployed controller. No comparison is made to a learned policy under a matched training or physical RAM budget.

## Methods and audit trail

- [widths.py](widths.py) computes marginal gains from binomial counts and supplies the four initial layer schedules. [machine.py](machine.py) uses integer prefix multiplicities and backward sums over completions. Queries are independent and the policies answer by complement, so this integrates over queries. The largest total is 51 times 495,918,532,948,104, within the integer range used. The numeric implementation asserts a maximum of 26 cards per color. The proof is independent of that implementation limit.
- The fixed-width comparator, **modulo**, stores the absolute count modulo a fixed width with unused states removed when the support shrinks. **base** takes the best of four shapes after eight policy graph sweeps. **more** continues eight more. **long**, **one**, **frequency**, **sequential** and **random** are the [exchange](exchange.py) proposals reranked by exact population return. Their shared candidate set uses whole incoming edges. Each method scores up to 64 full exchanges and may decline every one. Joint evaluation counts are matched. Local score computation and wall time are not matched. **restart** uses the long-term method's final shape and four starts. **nofeedback** and **no_exchange** are respectively the best initial graph and the exchanged graph with the reward channel disabled during planning and execution.
- In [population_7](results/population_7.json), [population_8](results/population_8.json) and [population_9](results/population_9.json), each ranked row records merge index, split index, true joint gain, sum of local long-term gains and sum of local immediate gains. All are integer correct counts. The latter two are scores on the original graph. They need not be additive after both changes. The first-pass code was fixed to skip splitting nodes with fewer than two reachable input edges before the controller freeze.
- **construct** comes from the proved interval rule, with no policy search. The [integer results](results/reentry.json) include every comparator. **forced** follows the success transition even when wrong. This is a controlled ablation of the deployment table, distinct from optimizing a controller without feedback. [blind.py](blind.py) optimizes an upper bound over all feedback-blind layered policies. Its reported full-suffix maximizer is an allocation in a relaxation and may be unrealizable.
- [tiny.py](tiny.py) uses explicit small decks and feedback to check the graph updates, including interactions between edits. [Unit tests](../../tests/test_recovery.py) independently propagate the serialized tables, check all first-error counts, confirm the failed primary comparison and verify the [rigidity certificate](results/tradeoff.json).
