# One response per past question

[Question](../../docs/research/onebit/QUESTION.md) · [Initial plan](PLAN.md) · [Follow-up](FOLLOWUP.md) · [Results in Chinese](../../docs/research/onebit/) · [Proof and paper](../../paper/onebit.md)

Run these commands from the repository root in a clean working copy. The training examples, model weights, per-question logs and predictions stay local under the ignored .aris directory. The repository includes only code and aggregates. Do not mix scores from different candidate sets.

## Data and execution

Follow the [delivery setup](../delivery_credit/README.md) through inputs, pool and cross. This supplies the pinned LoCoMo and LongMemEval-S files, the two original evaluators for the latter, and the cached 50 cross scores per question. Provide the [LoCoMo author script](https://github.com/snap-research/LoCoMo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py) at `.aris/lme-prep/locomo_eval.py`. The [recall adapter](../exchange/native.py) verifies its digest and executes its turn retrieval branch. The encoder interpreter and configuration follow delivery. The statistics interpreter used Python 3.14, NumPy 2.4.2 and SciPy 1.17.1. Matplotlib 3.10.8 is optional for the plot. No paid API is used.

~~~powershell
$env:PYTHONPATH='src'
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m experiments.onebit.run predict
python -B -m experiments.onebit.run score
python -B -m experiments.onebit.check budgets
python -B -m experiments.onebit.controlled

$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:MKL_NUM_THREADS='7'
$env:OMP_NUM_THREADS='7'
& $encoder -B -m experiments.onebit.named
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m experiments.onebit.check named
python -B -m experiments.onebit.rebase predict
python -B -m experiments.onebit.rebase score
python -B -m unittest discover -s tests -p 'test_onebit*.py'
python -B -m experiments.onebit.figure
~~~

Stop if a command fails. The plot reads published aggregates under results. The other commands write new reports under .aris/onebit53/reports for comparison. The initial [manifest](results/before.json) references the saved predictions and fitted likelihood parameters for the original run. Each score call verifies its own local files. Reruns across BLAS or Python versions may have different bytes.

## Reading the outputs

- [Primary](results/primary.json) contains the 5300 log, all folds, native evidence results and planned contrasts. A and B each receive one bit per training question. The fixed-size control uses a separate log with the same random order skipping empty positions. Full receives the privileged item labels. Each fold has no labels from the held conversation. A single log is reused across fits, including the transfer fit on all ten conversations. The candidate index, questions, features and model weights are additional resources. The bit budget applies only to the feedback.
- [Separate logs](results/seeds.json) reports ten independent exposure assignments on the same data. Full and product run only in the first. In the [length check](results/lengths.json) every size-five prediction is checked by set equality against its stored counterpart when available. Erased removes features involving an explicit match between queried name and speaker. Same-speaker pair features and the original texts remain. Only_name uses the one match feature in a single-support model with the original logit offset. Contrast uses a log probability ratio with the name match removed from the same model. This is a feature intervention.
- [Bytes](results/bytes.json) uses the original cross-encoder's returned UTF-8 byte count for each question, including four newlines, ignoring the upstream search. Prefix uses the stored delivery order, which for learned sets is candidate order, with no repacking. Exact chooses the best feasible five records from the common ten. The original five always fit. The speaker comparator maximizes speaker matches with an additive candidate-rank tie penalty under the cap.
- [Speaker input](results/named.json) evaluates the original-ranker pool and unrestricted 50-way alternatives. [Retraining](results/rebase.json) remakes the ten-record pool using speaker-prefixed ranking of the original 50. The one-bit rewards are recomputed with the same randomized positions. This is a separate trial, never extra training data. The cap_ rows optimize over all 252 five-record sets subject to that question's new cross-encoder byte total. Only the ranker sees the name prefix. Delivery always uses raw turns. This diagnostic uses LoCoMo only.
- [Controlled experiment](results/controlled.json) uses fresh simulated draws. Every sampled slate has a single bit. Failure counts are pooled because the estimator only sums the successful slate counts. For each degree and logging cost, mean and se describe regret at budgets one, two and six, averaged over opposite worlds. Population denotes the infinite-sample projection with a common tie rule. The balanced 3/4/5 design differs from the ten-real, two-empty design in the observational experiments.
