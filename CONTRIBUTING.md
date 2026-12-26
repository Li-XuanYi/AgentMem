# Contributing to AgentMem

Start a branch from `main`. Keep each pull request focused on one change.
For the local environment, follow the [setup instructions](README.md#run-locally).

- Add tests for behavior changes. Run `python -m unittest discover -s tests -v`.
- Use small synthetic fixtures. Keep credentials, private prompts, raw traces,
  and model checkpoints out of commits and issue reports.
- For experiments, record the command, task split, seed, budget units, baseline,
  and metric definitions. Report failures and resource costs alongside gains.
- Inspect `git diff --cached` before committing. Include the expected behavior
  and verification results in the pull request.
