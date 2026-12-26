# What one extra recorded bit changes

With 16 possible trigger times and one live state, 2,001 jobs recover the
orientation with probability **50.13%** from outcome triples. Keeping the
offered coin until settlement raises this to **98.74%** at the same job count.
Both calculations assume an exact trigger table with fixed relative signs.
They exclude the cost of discovering that table.

## Experiment

One version has a single unknown orientation θ ∈ {−1, +1} held fixed across
all jobs. An independent uniform header h selects one of m future choices
via a permutation π. Its binary reward has mean
θ · 0.8 · σ(h) · X[π(h)] for fair ±1 choices X. The program knows π and σ
in a local sign convention. Replacing all σ by +1 leaves the budgets unchanged.
The public clock carries no private data. All jobs receive fresh independent
headers and independent reward noise.

* A **fixed time** has strength 0.8/m. Only one header can hit that time.
* With **S states**, the program streams header bits b through
  `i = min(2*i + b, S-1)` starting at zero. It stops at π(i) with sign σ(i).
  Exactly min(S,m) headers hit. Conditional on a state and fixed random tape,
  any stopping distribution over later times has total mass at most one.
  Each time hits at most one header, so each state contributes at most 0.8/m.
  The achieved strength s = 0.8 min(S,m)/m is optimal.
* **Full table lookup** with access to the actual header reaches s = 0.8.
  This upper bound requires enough live state or access to the original header.
* **Retaining one coin** uses the same S-state stopping rule. The extra bit
  is the offered coin U before multiplication by the local sign. It survives
  until reward Y arrives. No hit indicator or time is observed.

For independent copies of this one version, a triple receives U, V, rUV
with independent fair U,V and public polarity r. Its vote rY₁Y₂Y₃ has mean
θs³. Each triple costs **three jobs**. Since the jobs have zero mean, a single
known polarity per group suffices. This counts individual groups across
polarities, whereas `lab.contact` takes a count *per polarity*. A retained
coin gives the vote UY with mean θs at **one job** per vote.

For odd n and positive vote strength w, the probability of recovering either
orientation by majority is

    P[Binomial(n, (1+w)/2) > floor(n/2)].

The likelihood ratio is monotone in the vote sum. Majority is optimal here
under equal priors and has the same error in both orientations. The script
evaluates the binomial survival function numerically and searches odd n.
It checks the threshold and the preceding odd count. For fixed target error
and small w the required n scales as 1/w². Thus triples cost order (m/S)⁶
for S ≤ m, while retaining the coin costs order (m/S)². The distinction
applies to this restricted measurement channel and this final sign only.

## Results

Let d = m/min(S,m). The table shows all power-of-two ratios for m in
{2, 4, 8, 16}. For each m, use d = m for fixed time and d = 1 for the full
lookup. The last two columns compare exactly 667 triples with 2,001 singles.

| d | s | Triples for 95% | Triple jobs | Coin jobs for 95% | Triple success | Coin success |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | .8 | 9 | 27 | 3 | >99.999% | >99.999% |
| 2 | .4 | 659 | 1,977 | 17 | 95.106% | >99.999% |
| 4 | .2 | 42,273 | 126,819 | 67 | 58.187% | >99.999% |
| 8 | .1 | 2,705,543 | 8,116,629 | 269 | 51.031% | 99.9996% |
| 16 | .05 | 173,154,781 | 519,464,343 | 1,081 | 50.129% | 98.740% |

At d = 16 the success probabilities at 173,154,779 and 173,154,781
triples are approximately 0.949999999898 and 0.950000000877. These are
calculated probabilities. No experiment executed hundreds of millions of jobs.

## Reproduction and checks

From the project root with Python 3.11+, NumPy and SciPy, run in PowerShell

```powershell
$env:PYTHONPATH = 'src'
python -B experiments/relay/budget.py
```

The default writes JSON to stdout. Add `--save` to create
`.aris/budget.json` exclusively. An existing file is never overwritten.

The script integrates the actual stopping program with `lab.strength` for
all 34 combinations of m and S = 1 through m+1, including saturation. The
largest absolute discrepancy from the formula was 3.34 × 10⁻¹⁶ or less.
For m = 2 and 4, every S through m and each orientation, `lab.execute`
also ran 32,768 fresh votes per format. Maximum absolute errors in vote
means were 0.01053 for triples and 0.00735 for singles, rounded up. Those
streaming checks test the vote law. The 95% thresholds come from the
binomial calculation.
