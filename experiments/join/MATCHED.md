# Fixed pair ceilings

Run `python -B experiments/join/matched.py` from the repository root with the
studies dependencies and `src` on PYTHONPATH. The script writes
`.aris/matched.json`. Each generated pair counts, including misses and
calibration. An unaffordable next batch fails the run. Early stops leave
unused pairs. All averages include failures.

## Cyclic writers

Product reachability checks the deployed action for **every finite word**,
including the empty word. Minimal recovery also requires equality of the
reachable, action-labeled transition tables after breadth-first renaming.
Here the true effects are ±.8, so their signs distinguish all distinct
effect values. Recovery does not require identical noisy amplitude estimates.
Redundant counts only correct policies with extra states.

Replaying the original 32 seeds per condition reproduced all 160 transition
tables, hit counts, pair costs and policy verdicts in `.aris/stream.json`.
The replay uses an inactive safety bound of 78 batches for capacity six.

| Pairs per batch | Method | Correct | Minimal | Redundant |
| ---: | --- | ---: | ---: | ---: |
| 2,048 | Router | 27 | 18 | 9 |
| 2,048 | Independent prefix | 26 | 22 | 4 |
| 16,384 | Router | 32 | 32 | 0 |
| 16,384 | Independent prefix | 32 | 26 | 6 |
| 16,384 | No continuation | 0 | 0 | 0 |

We sampled uniform transition entries and shuffled two positive and two
negative effects (seed 91527). We kept the first 12 distinct machines
excluding the original, requiring all four states reachable and a minimum
gap ≥ .64 under shared suffix lengths 0–4. This filters out harder small-gap
cases. Each machine has four noise seeds, reused across methods. On a correct
path, discovering three new states takes 1+2+3 comparisons, the other five
edges take at most 20, and calibration takes four batches. Hence the ceiling
is 30 batches of 2,048 or 16,384 pairs. No continuation uses length zero,
deliberately violating separation.

| Pair ceiling | Method | Correct / 48 | Minimal | Redundant | Budget | Capacity | Wrong | Mean pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 61,440 | Router | 45 | 40 | 5 | 2 | 1 | 0 | 44,587 |
| 61,440 | Independent prefix | 42 | 36 | 6 | 1 | 1 | 4 | 44,459 |
| 61,440 | No continuation | 0 | 0 | 0 | 4 | 4 | 40 | 22,357 |
| 491,520 | Router | 48 | 48 | 0 | 0 | 0 | 0 | 331,776 |
| 491,520 | Independent prefix | 47 | 47 | 0 | 1 | 0 | 0 | 336,213 |
| 491,520 | No continuation | 0 | 0 | 0 | 4 | 4 | 40 | 178,859 |

Budget, capacity and wrong-policy failures are disjoint. The 48 runs use
only 12 machines. Small differences do not establish a general advantage.

## Two-branch parity

We reused the eight 16-bit mask tasks from `bench.py`. The specialist knows
the parity family, with no access to masks, orientations, histories or task
states. For each branch and bit, use a common fair word with one bit flipped
in the second job. Couple fair actions by a random polarity S. Record S on
the nominated branch and zero otherwise. The signed product has expectation
±.8²/2 according to the mask bit. For orientation couple the actions by the
learned parity on the nominated branch and independently elsewhere. Record
only the second action and multiply it by the first reward. This gives the
same per-job fairness and three-symbol record limit with a stronger prior.
The specialist splits its ceiling evenly over 34 probes, rounding down.
Generic methods allow 256 batches of 256 or 2,048 pairs.

| Pair ceiling | Method | Optimal / 8 | Mean success | Budget | Capacity | No hit | Wrong | Mean pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | Router | 0 | .5545 | 1 | 0 | 0 | 7 | 53,344 |
| 65,536 | Independent prefix | 0 | .5000 | 0 | 1 | 7 | 0 | 15,904 |
| 65,536 | Specialist | 8 | .9000 | 0 | 0 | 0 | 0 | 65,518 |
| 524,288 | Router | 8 | .9000 | 0 | 0 | 0 | 0 | 429,568 |
| 524,288 | Independent prefix | 0 | .5000 | 1 | 7 | 0 | 0 | 345,600 |
| 524,288 | Specialist | 8 | .9000 | 0 | 0 | 0 | 0 | 524,280 |

Success integrates over all words. Runs without a writer get the fair
fallback .5. Both methods that reach .9 at the higher ceiling select the
optimal action on every word. These fixed allocations do not establish
the minimum cost achievable by either method.
