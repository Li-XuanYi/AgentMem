# AgentMem

[![Tests](https://github.com/Li-XuanYi/AgentMem/actions/workflows/tests.yml/badge.svg)](https://github.com/Li-XuanYi/AgentMem/actions/workflows/tests.yml)

AgentMem studies how long-running agents can use delayed feedback to decide
what to remember across tasks under a fixed memory budget.

The initial release provides a small, dependency-free recency baseline. It
retains the latest observations in memory and evicts the oldest first. The
budget counts items. Learned credit assignment and cross-session persistence
are research goals.

## Current research

[Research question and decisions](https://github.com/Li-XuanYi/AgentMem/issues/3) · [Evidence intervention pilot](experiments/oracle/README.md) · [Paired receipt review](https://github.com/Li-XuanYi/AgentMem/pull/2)

We are testing whether delayed feedback can teach agents which evidence to retain for future tasks. The current pilot tests a prerequisite: does selecting evidence improve a real tool action beyond a fixed rule? It does not train a memory policy.

## Run locally

Use Python 3.11 or newer in a virtual environment.

```sh
git clone https://github.com/Li-XuanYi/AgentMem.git
cd AgentMem
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in Bash, then run the following commands.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Try a two-item budget

```python
from agentmem import RecencyMemory

memory = RecencyMemory[str](capacity=2)
memory.write("task A / inspect input")
memory.write("task A / find missing field")
memory.write("task B / validate schema")
assert memory.read() == ("task A / find missing field", "task B / validate schema")
```

Reuse the same instance across tasks in a run. Call `clear()` between
independent runs. A capacity of zero gives a no-memory control.

See [the baseline](src/agentmem/recency.py), [tests](tests/test_recency.py)
and [contribution guide](CONTRIBUTING.md).
