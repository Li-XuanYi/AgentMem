# Historical studies

These directories contain the Python experiments from the earlier memory studies,
grouped by question. They are separate from the importable package. Use a fresh
environment and start from the repository root.

| Study | Question |
| --- | --- |
| [microstudy](microstudy/) | Can a new request reuse an earlier decision? |
| [general-memory](general-memory/) | When does a memory need to be available? |
| [memory-repartition](memory-repartition/) | When should finite storage be reorganized? |
| [cross-task-credit](cross-task-credit/) | Which delayed effects transfer to new tasks? |
| [credit-protection](credit-protection/) | Can changing a representation invalidate old credit? |
| [coevolution](coevolution/) | Which changes to state and credit are compatible? |
| [invention](invention/) | Can experiments and memory programs be generated together? |

The [first six groups](early-studies.md) contain 52 programs and 3 helper
modules. The [invention studies](invention/README.md) contain 58 programs and
2 helper modules. Each runner uses a temporary copy. Generated results,
private notes, and review transcripts are excluded.

```sh
python -m pip install -e ".[studies]"
python experiments/archive/run_early.py --smoke
python experiments/archive/invention/replay.py
```

Read the group instructions before a full run. Budgets and randomization
differ across studies. A successful smoke test checks execution only.
