# Reproducing the BABILong handoff study

[Findings in Chinese](../../docs/research/contacts/) · [Research note](../../paper/contacts.md) · [Aggregates](results/)

Run from the repository root. The benchmark run used Python 3.10 on Windows, pandas 2.3.3 for the earlier CSV projection and pyarrow 23.0.1 for the expanded test. Set PYTHONPATH to src and PYTHONHASHSEED to 0 before launching Python. Use a single thread for OpenMP, MKL and OpenBLAS. The optional figure uses Matplotlib 3.10.8. Small unit tests require no downloads.

~~~powershell
$env:PYTHONPATH = "src"
$env:PYTHONHASHSEED = "0"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B -m unittest discover -s tests -p "test_contacts*.py"
python -B experiments/decision_memory/story/assets.py --fetch-missing
python -B -m experiments.contacts.assets --fetch-missing
python -B -m experiments.contacts.freeze
python -B -m experiments.contacts.grade
python -B -m experiments.contacts.confirm
python -B -m experiments.contacts.audit
python -B -m experiments.contacts.monitor
python -B -m experiments.contacts.online
python -B -m experiments.contacts.unified freeze
python -B -m experiments.contacts.unified grade
python -B -m experiments.contacts.ambiguity
python -B -m experiments.contacts.figure
~~~

Both fetch commands verify source digests. The first uses the [earlier manifest](../decision_memory/story/manifest.json) for original QA2 and QA3, scorer code and archived predictions. The second checks [initial files](sources.json), [transfer text](transfer_sources.json) and [additional QA5 files](held_sources.json). These files and raw model outputs stay under .aris. Grading runs the verified upstream scorer locally. No model service or keys are required.

The two freeze stages write predictions and manifests under .aris/contacts56. Grading requires a match to [freeze.json](results/freeze.json) or [unified.json](results/unified.json) before reading the evaluation targets for scoring. The other eleven published JSON files come from .aris/contacts56/reports. The chart reads the published [block results](results/blocks.json). To compare the local outputs with the package, run the following Python from the repository root after the sequence above.

~~~python
from experiments.contacts.assets import HERE, ROOT, REPORTS, read
for file in sorted((HERE / "results").glob("*.json")):
    base = ROOT if file.stem in ("freeze", "unified") else REPORTS
    assert read(base / file.name) == read(file), file.name
    print(file.name, "matched")
~~~

## What to compare

| Protocol | Evidence | Interpretation |
|---|---|---|
| [Initial](PLAN.md) | [fit](results/fit.json), [grade](results/grade.json), [diagnosis](results/diagnosis.json), [hits](results/hits.json) | Original QA2-only induction. The primary test is the four original 16k tasks, 400 questions. Hits are correctness bits in file order. |
| [Role study](ROLES.md) | [audit](results/audit.json), [faults](results/faults.json) | Grammar coverage, scorer self-test, template permutations and exploratory reshuffles. These reuse stories. |
| [Independent blocks](CONFIRM.md) | [blocks](results/blocks.json) | Each block has eight distinct source stories. Count unique complete recovery per block. The same 100 downstream questions recur across all blocks. |
| [Unified reads](HELD.md) | [common](results/common.json) | New QA5 scoring and revised earlier tasks. The new_ rows exclude training overlap and, on expanded data, original event sequences. |
| Space checks | [monitor](results/monitor.json), [online](results/online.json) | State minimization and direct online replay. The 24 bytes encode comparison states only. The deployed reader has a separate 128-byte mutable array. |
| Post hoc diagnostic | [ambiguity](results/ambiguity.json) | Compare the erasure model with exhaustive reversal, then allow evidence from each current story. The current_only section starts with no direction observations from earlier stories. |

Indices are zero-based. An ambiguity case maps each input/output bit string to either null (clean) or the path and first incident edge of a reversal. Counts of rejected programs and counts of ambiguous blocks use different units. The diagnostic compares predicted answers directly without consulting labels. The mixture crossover reweights paired outcomes from the earlier block experiment and uses no additional samples.

The [original](https://huggingface.co/datasets/RMT-team/babilong) and [expanded](https://huggingface.co/datasets/RMT-team/babilong-1k-samples) editions overlap. Each expanded 16k file here has 999 rows. The [archived outputs](https://huggingface.co/datasets/RMT-team/babilong_evals) are aligned by row index and question. Input hashes were unavailable for the archived runs. Original GPT-4-0125-preview and GPT-4o mini rows cover QA2, QA3 and QA5 at 16k. For QA7 and QA8 we found GPT-4-0125-preview rows at 0k only. Expanded references are Gemini 2.0 Flash and Llama 3.1 70B Instruct. Use native scores for these comparisons. Literal matching of entire free-form responses is an audit only.
