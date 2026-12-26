# Paired experiments on delayed effects

Read [the mechanism, assumptions and proofs](METHOD.md). Run these commands from
the repository root after installing the package with the studies extra.

```sh
python experiments/join/bench.py
python experiments/join/stream.py
```

Both scripts print JSON. Seeds, priors, widths, counts, and failures are retained.
The programs use batched simulation with fresh fair tool choices. A delayed
result is reduced by a polarity and hit flag. In the fixed-depth lab receipt
order is shuffled jointly. There is no claim about actual elapsed time or
network faults. Controllers see aggregated estimates. Simulator state, exact
residual calculations and the truth table stay on the evaluator side.

## Fixed depth

The score is the expected success of the learned terminal action, integrated
over all words. A failed run reverts to the fair baseline. Each cell averages
eight random seeds. The cap is six states. In order, the controls replace
the paired prefix router by independent cross prefixes, use independent
continuations, or remove the eligibility flag and add independent sign noise
on misses. These use the same per-test allocation. The number of tests differs
because the discovered writers differ. This is not a matched-total comparison.

| Task | Pairs per comparison | Generated router | Independent cross prefix | Independent suffix | No hit flag |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQLite, six choices | 2,048 | .8379 | .7617 | .7188 | .7285 |
| SQLite, six choices | 16,384 | .875 | .875 | .7188 | .875 |
| Two random masks, 17 choices | 2,048 | .900 | .500 | .500 | .5954 |
| Permutations, 12 choices | 1,024 | 1 | .9746 | .500 | .8103 |

The six SQL operations and two dispatch choices were actually executed once
for each of 128 cases using a new in-memory SQLite database. Subsequent
trials use the resulting finite simulator. A constant dispatch achieves
37/64, the best conditional rule 56/64. At 2,048 pairs per test the router
hit its fallback once and the independent prefix variant three times. At
16,384 pairs each of the first two recovered the optimal policy in all eight
runs. The router needed 770,048 pairs per run on average there. These costs
are substantial compared to enumerating an accessible small simulator.

## Unequal ages and loops

A four-state environment has transitions (0,1), (2,0), (3,1), (1,3) and effects
(.8,.8,−.8,−.8). Random suffix length is uniform over 0 through 4. The code
uses a squared-distance gap bound of .64 and a cap of six states. The true
minimum gap is .896. Each learned policy is compared to the oracle by visiting
every reachable pair of controller states. A counterexample is saved if one
exists. One additional stream of 65,536 decisions is sampled per fitted model.

| Pairs per test | Prefix coupling | Suffix lengths | All-length policy passes / 32 | Mean attempted pairs |
| --- | --- | --- | ---: | ---: |
| 2,048 | generated | 0–4 | 27 | 47,232 |
| 2,048 | independent cross prefix | 0–4 | 26 | 47,488 |
| 16,384 | generated | 0–4 | 32 | 327,680 |
| 16,384 | independent cross prefix | 0–4 | 32 | 358,400 |
| 16,384 | generated | only 0 | 0 | 49,152 |

The last row deliberately violates separation. The independent cross prefix
still uses adaptive cohorts and synchronized continuations. Its success is
consistent with the theory. This pilot varies receipt noise, not the four-state
world. The apparent one-seed difference is weak evidence of sample efficiency.
These studies do not empirically establish the asymptotic lower bounds.
