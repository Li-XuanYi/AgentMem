# Reproducing the streaming archive study

[Chinese report](../../docs/research/intervals/) · [Paper and proofs](../../paper/intervals.md) · [Proposal](../../docs/research/intervals/QUESTION.md) · [Frozen plan](PLAN.md) · [Public results](results/)

Work in a clean copy from the repository root. Follow the [one-bit setup](../onebit/README.md) through the preparation of LoCoMo, the upstream packets, question vectors and the speaker-prefixed cross-encoder cache. This study uses the pinned original LoCoMo and author recall branch. No other corpus is scored. The aggregate files contain counts or numeric positions, with no dialogue text, model weights or embeddings. The required artifacts from earlier stages are as follows.

- .aris/lme-prep contains locomo10.json and locomo_eval.py.
- .aris/delivery38 contains packets.json, vectors.npy, vocab.json, pool.json and their manifests encoding.json and pool_stats.json, plus the frozen msmarco model folder.
- .aris/onebit53 contains named.npy and named.json from the [speaker run](../onebit/named.py). That script does not require fitting the earlier agents.
- The encoder environment needs the local [MiniLM snapshot](../decision_memory/dense/minilm.py). This run used Python 3.10, torch 2.10.0 CPU, transformers 4.42.4 and NumPy 1.26.4. The statistics environment used Python 3.14, NumPy 2.4.2 and SciPy 1.17.1. The plot needs Matplotlib 3.10.8.

## Commands

Use the statistics environment as python and the encoder Python executable as $encoder. Stop on any nonzero exit code.

~~~powershell
$env:PYTHONPATH='src'
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
& $encoder -B -m experiments.intervals.encode
python -B -m experiments.intervals.run freeze
& $encoder -B -m experiments.intervals.rerank
python -B -m experiments.intervals.run grade
python -B -m experiments.intervals.flow
python -B -m experiments.intervals.lifetime
python -B -m experiments.intervals.audit
python -B -m experiments.intervals.replay
python -B -m experiments.intervals.witness
python -B -m experiments.intervals.path
python -B -m unittest discover -s tests -p 'test_intervals*.py'
python -B -m experiments.intervals.figure
~~~

Fresh reports go to .aris/intervals54/reports. The figure reads published aggregates from results. The dense encoder scores one turn at a time in batches. Question embeddings use the same frozen model. The second reader scores only each method's selected ten. It can reuse cached pairs, including those from previous runs, but has no access to any other score when ranking a given slate. All tie breaking is deterministic for fixed scores. Hardware differences can change close ties.

## Implementation choices

1. [Writer](writer.py) stores a padded 1,024-byte model header and big-endian records. Each has an unsigned 16-bit position, session, byte length and UTF-8 text with the public speaker name. The model uses fp32 weights. Every call reconstructs features from surviving bytes plus the incoming session. The harness supplies the same frozen model each time. Runtime and offline audit caches are separate. A budget of 0 in file names denotes the 96-record count control. The unlimited reference bypasses the writer.
2. [Learning](learn.py) uses a fixed squared penalty of 8 on each coefficient, including the intercept. All scalar heads share 28 features. For C the two 28-feature heads and a 15-feature relation head use separate least-squares fits. The direct baseline jointly fits the same 71 columns to net change. A swap uses an otherwise fixed provisional assignment and a slack check. The batch variant updates remaining bytes as it goes, without re-estimating scores. Random admission uses a fixed seed to assign priorities by turn position. The latest-first control packs older records into leftover space when some recent records are too large.
3. [Teacher](credit.py) computes exact contributions on a count model. The sampled control averages 32 hypergeometric trials per nonempty role per old question using a shared random stream per dialogue. These are supervised experiments. They do not learn solely from a scalar deployment reward. The uniform-size comparator uses the analytic Shapley value for this coverage game.
4. [Freeze and read](run.py) constructs independent folds, leaving the held dialogue out of scalar and pair training. Training teacher inputs are materialized offline. The deployed step takes only bytes, incoming session, fixed parameters and capacity. The provisional teacher for each old dialogue excludes both that old dialogue and the held one from its scalar fit. Diagnostics run after the storage and readout choices are fixed. [Scoring](evaluate.py) checks every returned position against the archive before evaluating it.

## Reading the aggregates

- [16 KiB](results/dense16384.json), [8 KiB](results/dense8192.json), [32 KiB](results/dense32768.json), [96 records](results/dense0.json) and [second reader](results/second.json) contain the paired results. The primary family is only A and C versus cite at 16 KiB on the dense reader. Additional p-values are exploratory. The transfer row freezes the 16 KiB writer A at other byte limits.
- [Flow](results/flow.json) counts transitions from citation count to each method on the final state. Missing, unread and complete refer to questions with at most five distinct references. [Lifetime](results/lifetime.json) classifies the first irreversible loss of required evidence. A simultaneous first loss of old and new turns counts as mixed. The shared cohorts use the earliest joint success at least the specified number of sessions before the final boundary. The age distribution counts sessions from admission of the youngest previously stored reference lost at that first loss.
- [Opportunities](results/opportunities.json) counts outcomes against the provisional archive along each policy's own trajectory. A strict repair is per question. Silent pairs have zero aggregate addition and deletion effects and positive joint net change. Aggregate cancellation need not mean both edits are harmless to every question. The offline_final entry reopens all past records only for an upper-bound diagnostic.
- [Replay](results/replay.json) compares alternative single interventions along the same C trajectory and then rolls forward C. The skip branch retains the provisional archive. First uses the best sum of true individual effects, exact the best true joint change. Ties prefer doing nothing and then the first legal pair in original position order. Both oracles see held labels, only for the diagnostic. Counts span overlapping continuations, not independent test episodes. [Reversals](results/reversals.json) logs all exact changes with a negative final effect. Conversation, session, turn and eligible-question indices are zero-based within their parent. Evidence sets and changing archive positions are numeric, with no text.
- [Uniform-prefix curves](results/paths.json) give exact probabilities for random record counts, a different sampling law from byte packing. The tests compare the formulas with literal rankings, including ties, and verify the irreversible writer, clock, costs, reranking and delayed effects.
- [Selected witness](results/witness.json) reruns the two continuations in conversation index 4 from the original session inputs. The checker sorts on the surviving records directly at each boundary, validates all ten sets of changed coverage bits and records the final ranks. Turn IDs index the conversation from zero. Add one to the session index when reading the narrative.
