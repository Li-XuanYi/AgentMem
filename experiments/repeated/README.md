# Repeated handoffs

[Protocol](PLAN.md) · [English draft](../../paper/repeated.md) · [中文报告](../../docs/research/repeated/)

Each planner supplies a deterministic prefix and its original set of wins. Board numbers index the lexicographic list of pairs of mine positions, starting at zero. Public histories are sorted strings of clues. A protected history represents every original winning world with that transcript. World indices internal to a certificate in cuts.json are positions in the ordered list of **winning** boards. The witness and fixed replay ledgers explicitly identify global board numbers.

## Verification

Run from the repository root. The following checks of stored certificates and policies need only Python 3.11 or newer.

~~~sh
python -B -S -m unittest discover -s tests -p "test_repeated*.py"
python -B -S -m experiments.repeated.fixed
python -B -S -m experiments.repeated.rows
~~~

For full recomputation we used CPython 3.14.0, NumPy 2.4.2, SciPy 1.17.1, POPGym 1.0.7, Gymnasium 1.2.2, python-sat 1.9.dev27 and Matplotlib 3.10.8. Use a separate environment. Leave assertions enabled. The commands below write results under this directory. Solver versions and tie breaking can affect the programs and resource counts. Verify the saved run before regenerating it.

~~~sh
python -m pip install "numpy==2.4.2" "scipy==1.17.1" "popgym==1.0.7" "gymnasium==1.2.2" "python-sat==1.9.dev27" "matplotlib>=3.10"
python -B -m experiments.repeated.study
python -B -m experiments.repeated.fixed --solve
python -B -m experiments.repeated.construct
python -B -m experiments.repeated.repair
python -B -m experiments.repeated.starts
python -B -m experiments.repeated.witness
python -B -m experiments.repeated.audit
python -B -m experiments.repeated.figure
python -B -m unittest discover -s tests -p "test_repeated*.py"
~~~

## Certificate format and independent checks

The [input rows](results/rows.json) are offline evidence. For each prefix and cut, array position i is a local protected-row index. Each row records the global board ID, zero-based public-history index, observed clue string, original one-cut message, winning action suffix and mapping of each required action to its reply. Group rows by history to recover the unsplittable blocks. Group by old to reconstruct the frozen partition. The export can be regenerated with `python -B -S -m experiments.repeated.rows --export`.

1. For each component of a reduced certificate, intersect the action keys of its rows. Multiply these lists to obtain all legal first-action tuples. A tuple can occur only once. Entries in its witness are pairs of component number and reply. For each such pair collect every row with that reply, then remove the selected action.
2. Each tuple must list nine distinct nonempty blocks. Combine the rows in every pair of blocks and ask whether any universally safe action can start a decision tree that completes both. Recurse on every reply, allowing unrestricted scratch space. All 36 pairs must fail. The checker independently rebuilds the frozen next-width table and the separate reduced negative witnesses. It validates tuple coverage and indices. Repeated-world projections cannot be used as estimates of incidence.
3. For the depth-11 witness, take the full public histories listed in the projection of [witness.json](results/witness.json). Force the indicated equalities. Enumerate partitions modulo code renaming. Each first code must admit a click shared by all its rows. Each nonempty response branch needs one second-layer rule. Enumerate a second click and a legal final click for each reply. Reject a rule if it fails any row assigned to that branch. Test if at most six rules can cover every branch. The saved positive tables cover the complete population. The standard-library witness tests perform both checks.
4. To check the replay maximum, run [fixed.py](fixed.py) without --solve. Each multiplier must be a nonnegative integer after a common scaling. Bound every residual coefficient with the corresponding variable domain. The resulting integer upper bounds hold on both branches of the optional case split. Re-run each listed two-cut exclusion and its single-row deletions by enumerating partitions. Finally, check that each submitted policy matches exactly the declared scripts.

## What each result measures

- [Search](results/search.json) compares unrestricted layered SAT with the same formula plus one necessary condition. Both have nominal budgets of 50,000 solver conflicts, with small backend overshoots. The shared input comes from the [frozen one-cut study](../obligations/results/proofs.json). A one-hot state selects one action. Each winning row must execute a permutation of its obligations. A common state and reply force the same next state. The first state is shared by public history. State numbering follows first use within each layer. The optional six_first probes limit only the initial layer to six. The frozen probes always use eight states and a separate 10,000-conflict budget. They permit coarsening whole old groups but prohibit splitting them. Duplicate frozen entries at one depth refer to a single shared run. Unknown means the solver stopped without a decision. Positive programs are executable. Negative SAT status alone is a solver result. The selected claims also have separate lower-bound checks.
- For every frozen grouping with a projected clause, [seam.py](seam.py) checks all admissible first choices. The next layer must keep rows with the same first code and reply together. For each tuple, a conflict clique lower-bounds the next width and a legal first-fit grouping gives an upper bound. The old independent conditional planner checks each clique pair and each upper-bound group. The minima of the lower and upper bounds agree. After this second cut the decoder is unrestricted.
- [Projected constraints](results/cuts.json) contain reduced row sets, all admissible action tuples and nine conflicting next blocks per tuple. Shrinking tries removing a row once, keeping a deletion if all remaining tuples still have a clique proof and their number is at most 96. These are sufficient sets, without minimality claims. The projection timing includes shrink and construction. The separate inspection for the explanatory table does not feed the solver. [Witnesses](results/witness.json) cover selected equality constraints at depths 11 and 12. The examples were found after looking at the model. The timings cover checking these fixed examples. Discovery time is excluded from the SAT comparison.
- [Exact replay](results/fixed.json) maximizes the number of original winning scripts that can still be followed exactly. A linear relaxation counts distinct actions additively and takes the maximum width for their different reply branches. Solver proposals are checked by partition enumeration. The final upper bounds use exact integer-weight sums of valid inequalities, including two cuts and a case split on board 29 for the optimal prefix. The unconditional success optimum for changed scripts remains open.
- [Constructive search](results/construct.json) optimizes how many protected boards can finish. It uses 100 layer sweeps and 20,000 path repair proposals. Seeds 2 and 7 are exploratory choices. The surrogate uses dummy zero replies for illegal clicks on unsuccessful trajectories. Real evaluations stop at a mine or timeout. [Repair](results/repair.json) and [five additional starts](results/starts.json) apply 4,000 proposals per condition to the same replay witnesses. The attempt budgets match within this sensitivity comparison only. The initial program for constructive search differs.
- [Deployment audit](results/audit.csv) stores 120-bit win masks, exact script counts, native returns, and wins gained and lost **relative to the full prefix planner**. The figure compares win masks with the respective repeated exact-replay policy. These two baselines differ. The registered prefix defaults unmatched histories to message zero. The controller never sees board state. The evaluator supplies a clock and compares full action traces, observations, termination and rewards with POPGym, caching identical replays. Each layer has K records of four bytes each. The initial mapping charges one byte per protected history value. Public history lookup, the original prefix planner and its memory are outside this suffix measurement.
- [grow.py](grow.py) contains an ancillary SAT repair attempt. Starting with constant cell 15, pass widths of seven layers, budgets of 200, 500 and 1,500 conflicts per candidate, and seeds 52, 53 and 54 with CaDiCaL 1.9.5 only reached 29 and 18 wins in an exploratory run. This did not enter the matched comparison. Its independent table interpreter is used in the tests.
