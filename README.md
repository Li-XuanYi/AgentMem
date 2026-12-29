# AgentMem

[![Tests](https://github.com/Li-XuanYi/AgentMem/actions/workflows/tests.yml/badge.svg)](https://github.com/Li-XuanYi/AgentMem/actions/workflows/tests.yml)

AgentMem studies how long-running agents can use delayed feedback to decide
what to remember across tasks under a fixed memory budget.

The package includes a small, dependency-free recency baseline. It
retains the latest observations in memory and evicts the oldest first. The
budget counts items. The [historical experiments](experiments/archive/)
cover memory reorganization, delayed credit and changing representations.
They run separately from the baseline and require the optional studies extra.

## Research programs

The [handoff rule study](docs/research/contacts/) asks whether a long task
needs a rule learned from earlier tasks. On BABILong QA7, assuming distinct
giver and recipient, just five stories identify the complete rule. All 100
determine the answer without earlier direction examples. The
[note](paper/contacts.md) measures this gap and the cost of treating two
contradictions as one bad event.

The [retrospective credit study](docs/research/reserve/) asks which rejected
records a writer needs to reconstruct a different past. On 84,743 single
deletions, a compact reserve reproduced the full-scan choices exactly.
Learning from those replacements reduced retrieval coverage. The
[research note](paper/reserve.md) derives a minimum payload rule and
shows why 158 changed outcomes involved only 17 distinct questions.

The [streaming archive study](docs/research/intervals/) follows 222 memory
decisions to the end of their conversations. At 36 boundaries a locally
optimal exchange improves immediate coverage but reduces final coverage.
In [one replay](paper/intervals.md) the exchanged records have both vanished
before a new fact arrives. Both archives retain it, at ranks five and seven.

The [one-bit retrieval study](docs/research/onebit/) asks what can be learned
when each past question leaves just one coverage bit. On LoCoMo, adding the
speaker to the same ranker's input shrinks a learned ten-point improvement
to less than one point. The [draft](paper/onebit.md) gives the support order
at which varying the number of retrieved records identifies decisions at
unseen budgets, and measures the cost of estimation.

The [repeated handoff study](docs/research/repeated/) shows how a six-message
encoding can force ten messages at the next boundary. Changing the grouping
keeps all 102 MineSweeperEasy wins with six messages first and at most seven
thereafter. The [draft](paper/repeated.md) gives a separation for longer
tasks and tests when two individually safe merges fail together.

The [handoff study](docs/research/obligations/) asks when an agent can
recover a distinction while finishing its work. On all 120 MineSweeperEasy
boards, a planner reaches the 102-win upper bound. Three bits preserve
those wins at any one of 13 separately compiled handoffs. The [draft](paper/obligations.md)
shows why checking pairs of histories can miss a conflict that concerns
three or more. The worker needs a separate program and working state.

The [teacher replay study](docs/research/teachers/) audits 6,000 published
PPO-GRU demonstrations. On 3,000 identical counting streams, a seven-bit
policy scores 0.09451 more on average. On 3,000 partially observed matching
boards, a three-byte policy has at least 2,737 strict return wins under
every compatible completion. The [proof](paper/teacher-replay.md)
distinguishes the return guarantee from estimated task completion.

Two theory notes study [which paths can share an address](docs/research/survival/)
and [the price of protecting an earlier instruction](docs/research/overwrite/).
The [deadline proof](paper/overwrite.md) gives an exact clocked optimum and
identifies the horizons at which a stationary writer must lose. These
proposals did not pass the gate for benchmark evaluation.

The [feedback study](docs/research/recovery/) gives an optimal layered
controller for balanced binary counting under an address budget. At seven
bits every mean-return optimum completes 0.478% of episodes without error.
A lower-scoring controller completes 1.567% without error. The
[proof and benchmark results](paper/feedback-counting.md) separate recovery
after a mistake from preventing the first mistake.

The [continuation audit](docs/research/continuation/) asks when a bit can be
hidden for one action but cannot be erased without a detour. This happens
in at least 57 of 108 deliberately paired histories from 6,144 new BabyAI
seeds. The [research note](paper/continuation.md) gives the information
conditions, proof, effect sizes and unresolved cases.

The [restored histories study](docs/research/loops/) finds two BabyAI histories
with identical observations and actions for 174 steps. Their unique optimal
next actions differ. A learned bit saved 271 steps over the official expert on
3,072 BossLevel missions. Single-goal demonstrations saved 619 steps.

The [daily handover study](docs/research/handover/) follows one payment case
where changing a single byte on day 10 fixed actions on days 12 and 14. Across
64 new streams, long-term credit learned the same priorities as one-step
credit and did not establish an advantage over the hand-coded comparator.

The [future visits study](docs/research/promises/) distinguishes skipping a
visit from erasing the obligation. On 6,144 new BabyAI tasks, deferring visits
saved 1,898 steps over a progress tracker. A simpler one-step check saved
2,371. Seven failures in the first sample show why an efficient plan can
still be an unsafe memory update.

The [BabyAI omission study](docs/research/omission/) finds four update
rules that fit every single-goal demonstration equally well. Transferred
to longer tasks, they save 0, 111, 0 and 347 actions. Withholding a planned
subgoal during training identifies the persistent rule from task outcomes.
Shorter parallel tasks and budget-matched policy search recover it too.

The [BabyAI progress study](docs/research/errands/) exhibits two histories
with the same map and the same last 85 actions and observations. The unique
shortest next actions are opposite turns. On 2,048 separate GoToSeq missions,
remembering early completions saved 459 actions over the official expert.
Deleting one observation at a time accounted for only 140 of those actions.

The [cross-domain reference study](docs/research/offers/) uses ConvLab-2
to test when an assistant should reuse an earlier constraint. A learned
condition repaired 14 of 1,024 simulated dialogues and broke none. A fixed
condition and direct policy search matched it. In training, a single
intervention sometimes created new occasions to apply the same rule.

The [action order study](docs/research/frontier/) tests whether two
equally costly actions can leave different amounts of space for later
decisions. On POPGym ConcentrationHard, a three-byte controller finished
1,970 of 2,048 deals. Matching its rival's reservation for the first pass
removed the completion advantage on a separate set of deals.

The [commitment study](docs/research/commitment/) asks when an agent
should wait before using two records together. In POPGym, a five-byte
controller reduced search costs, while smaller budgets favored a longer
list of distinct records. A pathwise proof separates credit relative to
a fixed baseline from the causal effect of changing one decision.

The [single-replacement study](docs/research/exchange/) traces each
decision to the proposed memory, the record it would displace, and the
choice to proceed. Gains across held-out LoCoMo conversations reversed
on two other datasets.

The [evidence delivery study](docs/research/delivery-credit/) measures how
often changing the top five records repairs a missing fact or pushes out a
necessary one. It also tests when temporarily hiding a summary reveals a
second way to answer the same question.

The [bounded session retrieval study](docs/research/fragment-index/) compares
two memory writers with classical and hybrid retrieval baselines. It measures
how many failures a different write could repair when both the index and the
text returned to the agent have byte limits.

The [active information acquisition and decision tables](docs/research/credit-tests/)
study reports an independent replication in Memory-RL and a readout audit on
CATCH-Compose. It explains when a decision-based filter is indistinguishable
from retaining every condition.

The [decision-memory study](docs/research/decision-memory/) records 21
hypotheses, three independent reviews per hypothesis and five feasibility
tests on BABILong, LongMemEval-S and historical τ-bench trajectories.

Two studies explore how to [discover missing distinctions](experiments/invention/)
and [upgrade a running job without replay](experiments/retrofit/). Both use
synthetic event streams. A third asks [when to allocate temporary state](experiments/refinement/)
to measure the effects of earlier writes. The [research note](docs/ideas/live-credit.md)
separates the feedback models and the limits of their results.

See the [current research plan](docs/research.md) for the proposed MemGPT
comparison and the [compression checks](experiments/protection/) for a
controlled study of how to retain future action differences.
The [receipt study](experiments/receipts/) tests which order to look up
after a write and when a correct final database can hide a repeated attempt.

The new studies ask how an agent can change the state it remembers to
measure credit for an earlier task. The core package uses Python's standard
library. Run the simulations after installing `python -m pip install -e ".[studies]"`.

| Program | Observable feedback | What the agent constructs |
| --- | --- | --- |
| [Paired trajectories](experiments/join/) | Delayed reward with a hit flag | A state machine and a policy for comparing future effects |
| [Across versions](experiments/relay/) | Only the terminal outcomes | Relative credits and a stopping rule for later measurements |
| [State splitting](experiments/bridge/) | Three outcomes with two independent pair sources | Additional states that can identify a retired task's credit |
| [Late queries](experiments/recode/) | A pending decision and later tool observations | A one-bit update that supports an entire class of future targets |
| [Pending scores](experiments/settle/) | An interruptible older score and new delayed effects | A stochastic writer and a decoder that share one slot |
| [One sampled update](experiments/witness/) | One old transition and a randomized terminal feedback bit per job | A memory rule, a retrospective risk bound and a test for missing observations |
| [When to switch](experiments/switches/) | Signed terminal return averages from active trials | An event-triggered controller and a test of the reward gained by its switches |
| [Relations between pending jobs](experiments/relational/) | Terminal comparisons on selected pairs, or plan outcomes in a separate retail sandbox | A relation, its update rules and a test for when to query again |
| [Evidence from failed pairs](experiments/rescue/) | One attempted binary plan per logged pair and optional fresh tests | A register program, a chain of evidence for each read and a check after refinement |
| [Late corrections](experiments/amend/) | Terminal outcomes from resettable trials with two branches per event | A reference trajectory and a rule to rewrite older memory cells when one-at-a-time checks miss joint effects |
| [Learning after repeated compression](experiments/panels/) | Terminal feedback on fresh jobs and a constrained final observation | A schedule for collecting delayed evidence, tests that distinguish earlier cues and a state update program |
| [Delayed corrections](experiments/latebind/) | Outcomes after source choices expire, plus optional tool receipts | Rival keyed writes and a test that distinguishes a faulty rule from an isolated failure |
| [Questions after a write](experiments/afterwrite/) | Terminal scores from previously used sandbox branches | State updates, checkpoint selection and a decision tree to test a later claim |
| [Evaluating new rules after values expire](experiments/overlap/) | Late reuse of tool arguments in two τ-bench domains | A summary that predicts retention and read positions for later programs, plus a per-field audit of regressions |
| [Discovering dormant memory](experiments/echo/) | Joint terminal success in resettable SQLite and queue jobs | A failed decision produces a test, an independently addressable memory region and rules for moving old values |
| [Early writes and later decisions](experiments/displacement/) | Scores after varying the timing and source of tool calls | A keyed memory program, tests for masked errors and a search for receipts that change decisions on other items |
| [Memory v0](experiments/nexttask/) | One randomized outcome per pair of attempts | A streaming test for an earlier event and a check of which outcomes it changes. The pilot found no clear gain. |
| [Which evidence should survive compression?](experiments/grounding/) | Paired argument changes and a skipped-call control on retail logs | A compiler for evidence withdrawal tests. It preserved the tests, but the learned edits caused more failures than repairs. |
| [What is known when memory is written?](experiments/rebirth/) | New programs installed after writes, with a shared budget for testing evidence | A storage bound and an audit of future decision opportunities across eight DC-Bench domains. A recent window with persistent variables remained stronger. |
| [Two returns, four continuations](experiments/fourway/) | Actual retail tool responses after a controlled argument error | A fixed ledger and normal lookup each solve all four continuations. The original identical-call failure condition was unavailable. |
| [Which distinctions can be tested together?](experiments/coexist/) | One terminal bit after a late comparison and updates to a concurrent task | Exact constraints on learnable distinctions in a finite model. A fixed reference flag wins on both score and single-job deployment size. |
| [Learning after history expires](experiments/deferred/) | One terminal outcome per sealed stream | Successive installation of conditional memory rules, tests for unresolved alternatives and a matching space bound. A recent window won the separate DC-Bench diagnostic. |
| [Testing a proposed memory merge](experiments/within/) | Several delayed binary decisions on one controlled timeline per job | A bound on which distinctions can be tested, executable probes and a storage audit. The best fixed order cost less for a single live job. |
| [Recoverability and applicability](experiments/applicability/) | One delayed decision per task and an ordinary lookup of one old value | A frozen-write test for [#6](https://github.com/Li-XuanYi/AgentMem/issues/6) and [#7](https://github.com/Li-XuanYi/AgentMem/issues/7). The fixed rule already achieves perfect accuracy. |
| [Learning updates from joint outcomes](experiments/twins/) | Coupled random inputs, one delayed reward per stream and separately billed calibration | Tests that compose into a memory update under a finite group assumption. A separate [60-order audit](experiments/twins/REFUNDS.md) checks which refund details a normal lookup can recover. |
| [Memory that supports later credit tests](experiments/faults/) | Independent jobs, one-bit streaming tests and a final binary response | A compiler for archives with reproducible tests, a certificate when a larger archive cannot help, and separate tests on SQLite transactions. |
| [Which version still applies?](experiments/versions/) | Logged calendar decisions, constructed refund branches and selectively revealed outcomes | Seven matched retrieval failures and an estimator for gains and losses from a changed acceptance rule. A fixed latest-value ledger solves both template checks. |
| [Learning from pending feedback](experiments/dissent/) | One attempted operation and one delayed bit per task | A compiler for distinguishing hypotheses, a query bound and a separate experiment that induces reset rules. Public-source transfer remains below the default action. |
| [Changing the question after compression](experiments/recheck/) | One terminal bit per trial and optional lookups of old receipts | Learns memory updates and tests which policy changes need one lookup, a growing number of lookups or evidence lost at write time. A fixed program also solves all 144 long tasks. |

The [order-level replication](experiments/relational/ORDERWISE.md) tests
whether protecting a whole task can still harm individual orders.

See the [equal-budget controls](experiments/join/MATCHED.md) and
[one-bit sensitivity analysis](experiments/relay/BUDGET.md). These are
finite controlled experiments. Simulated job counts, exact-moment runs
and real database calls are distinguished in the study notes.

The [switching study](experiments/switches/) asks which action differences
can be detected when a compression boundary erases local state. It includes
a [capacity result](experiments/switches/METHOD.md) and a two-order experiment
with independently controlled receipt availability and stale reads.

The [sampled-update study](experiments/witness/) distinguishes learning a useful rule
from measuring its exact effect. It includes a two-cohort simulation and
a byte-capped replay of order selection on public retail traces.

For concurrent scores see [the capacity theorem](experiments/settle/METHOD.md)
and [the SQLite example](experiments/settle/). A pending scalar score
is preserved in expectation. Exact preservation of individual scores is
a different resource requirement.

## Run locally

Use Python 3.11 or newer in a virtual environment.

```sh
git clone https://github.com/Li-XuanYi/AgentMem.git
cd AgentMem
git switch research/memory-credit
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
