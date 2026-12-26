# Memory for another task's credit

[Derivation and restrictions](METHOD.md) · [Controller](../../src/agentmem/bridge.py)

Install the studies extra from the project root and run

```sh
python -m pip install -e ".[studies]"
python -m unittest discover -s tests -p test_bridge.py -v
python experiments/bridge/free_times.py
python experiments/bridge/tracefree.py
python experiments/bridge/retire.py
```

The unit tests compare the compiler to independent enumeration of arrival
labels and signs on 54 small machines with 252 machine/budget combinations.
The free-time check enumerates all 6,561 three-step response tables with
entries in {−1,0,1}. All 6,528 nonadditive tasks give a nonzero response
without a copy. Of these, 62 require a gap. For 24 additive tasks a single
copy suffices. The remaining nine are constant or depend only on step one.

## Fixed-time intervention

The diagnostic in tracefree.py supplies an old relative sign equation. It
reflects the response after the pilot, which preserves all pair laws.
With exact pilots the mean middle response and the number of correct old
signs out of 64 seeds using 128 triples per setting were

| Family | No extra state | One extra state | Correct signs |
|---|---:|---:|---:|
| Single loop | 0 | .80000 | 0 → 64 |
| Triangle | .49375 | .56875 | 53 → 62 |
| Even cycle | .57500 | .57500 | 60 → 61 |

The leaf multiplier is .64. Independent draws across settings explain
differences at equal signal. All other exact-pilot trials abstained.
At 131,072 pairs per regime the triangle gave 59 correct in both settings.
The even cycle exceeded pilot capacity on 31/64 seeds, up from 20 at
8,192. At 8,192 there was one wrong sign without a spare on this family.
An inaccurate writer can create accidental spare states. The compiler's
optimality is conditional on the supplied model.

## Measured retirement

In retire.py the old response comes from seven binary actions in an
in-memory SQLite dispatch environment, enumerated once, centered, scaled
by .6 and randomly reflected before training. Both pilots use independent
binomial draws of the exact terminal product laws. The old and active
writers have capacity 8 and 5, respectively. The assumed squared separation
bounds are .08 and .11. Observe one relative equation using fresh paired
jobs in two regimes. Retire the SQL service before generating a path with
two fresh copies of an unsigned one-step task as leaves. The verifier alone
uses the old table afterward. Compare the two state budgets on the same
seeds. A single alternative costs four jobs per pilot comparison sample
and seven per downstream sample. Effective job counts include both pilots.

| Active family | Per pilot regime | Downstream n | Mean jobs | Correct sign 0 → 1 spare | Full recovery 0 → 1 spare |
|---|---:|---:|---:|---:|---:|
| Single loop | 65,536 | 256 | 48,498,432 | 0 → 29 | 0 → 0 |
| Single loop | 4,194,304 | 2,048 | 2,213,558,272 | 0 → 32 | 0 → 32 |
| Triangle | 65,536 | 256 | 56,674,048 | 17 → 17 | 0 → 0 |
| Triangle | 4,194,304 | 2,048 | 2,678,601,728 | 32 → 32 | 32 → 32 |

Each cell has 32 seeds. Unresolved signs count as failures. Correct sign
means alignment with the estimated writer using an external inner product.
Full recovery requires maximum absolute error below .15 across all 128
old centered conditional means reconstructed by summing increments.
This does not bound each individual increment by .15. There are no wrong
signs in this table. Scripts emit trial-level JSON. These are simulated
workloads with small response tables and expensive pilot sampling. They
establish neither useful cost at scale nor performance on general agents.
