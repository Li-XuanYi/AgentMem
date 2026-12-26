# Revise a pending measurement after discarding its context

See [the model, compiler and proof](METHOD.md). The two programs are
[recode.py](../../src/agentmem/recode.py) for a given query menu and
[charter.py](../../src/agentmem/charter.py) for a continuum of later revisions.

```sh
python -m pip install -e ".[studies]"
python experiments/recode/check.py
python experiments/recode/frontier.py
python experiments/recode/workload.py
python experiments/recode/surprise.py
```

* **Enumeration.** All 768 two-goal binary sign cases agreed with a
  deterministic flip oracle. Of 256 cases per reveal time, 64, 32 and 16
  were achievable at unit gain with zero, one and two early symbols.
  There are also sparse support and stochastic update checks.
* **Sharpness.** With δ=.25, sizes 2 through 7 attain gain one when the
  query comes first, δ^(1−1/n) after the pair and zero after the next
  symbol. The independent block tests (n,B) = (2,2), (2,3), (3,2)
  give .25, .125 and .15749013. The LP here sees an explicit finite
  adversarial subset. The theorem and protect() cover the full class.
* **SQLite.** The first update reads a warehouse. The last reads a route.
  Calibrate two contrasts by executing 128 synthetic order checks in an
  in-memory database. For each condition run 65,536 cases with a random
  late query. At gain one both absolute errors were below .005 for the
  native and shifted receipt distributions. Keeping only the assignment
  and regressing the target on route gave errors above .15. Full logs
  gave errors below .0032. Changing the target while keeping a stale
  calibration gave errors .1134 and .1142 for the compiled plan. One
  seed, shared draws under drift. The route baseline minimizes squared
  error for predicting the table under uniform strata. It need not
  minimize error for the final aggregate.
* **Unknown future goal.** In surprise.py, 16,384 old decisions per seed
  are rewritten before the new residual table is sampled. The new
  workflow independently draws a rotation and signs. Learn its signed
  errors from binomial observations on a known four-level grid.
  protect() receives only a seed and floor. No future queries are
  passed to it. finish() compiles an operator or returns a conflicting
  rectangle. Effective gain was .353553. With 32 calibration cases per
  cell, 18/32 seeds were accepted and 14 rejected. With 128 or 512 all
  32 were accepted. No wrong table passed on these seeds. Conditional
  mean absolute errors at 32 and 128 were .01376 and .01424 compared to
  .00386 and .00390 retaining the full data. A compatible estimation
  error can still pass. The new concept is a grid-fitted signed response
  table in a planted task family.

All commands emit JSON or JSON lines. No large-model interactions are used.
The measurements assume a live work object that generates later evidence.
Old receipts have yet to arrive. Feedback after destruction of every link
to the original assignment is outside this experiment.
