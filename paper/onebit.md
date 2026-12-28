# How much credit is hidden in one retrieval result?

## What the reader tells the writer

A retrieval agent can hand at most five records to its reader. We consider a narrow model of delayed feedback. At the end of an old question, the writer learns only whether the delivered records contained all the references. The next question has a different history. Can it learn which records belong together? If one observation is all we can afford per old question, what changes when some reads deliberately leave positions vacant?

Let $T$ be the hidden nonempty set of necessary records and $Y(S)=[T\subseteq S]$. A missing record outside the pool makes all rewards zero. At a fixed feature context let $p_T$ denote the conditional mass of a particular set. Then $F(S)=E[Y(S)]$ sums the masses of contained sets. Every identification statement below concerns this regression function under repeated sampling at a common context. A single observation cannot recover the labels of a unique question. Our empirical models share weights across questions.

## Which interventions matter?

**Two support sizes.** Suppose every feasible requirement is a singleton or a pair among $n$ turns, with remaining mass on failure. With uniform sampling of all size-$k$ subsets, $2\le k\le n-2$, the entire response surface at that size identifies the optimal size-$k$ decision. It need not identify even the best single turn. Adding reads of size $k-1$ suffices to identify every coefficient.

To see the obstruction take a vector $a$ with zero sum and two different entries. Add $\epsilon a_i$ to each singleton probability and subtract $\epsilon(a_i+a_j)/(k-1)$ from each pair probability. Start with strictly positive uniform masses per order and choose either sign of a sufficiently small $\epsilon$. Total mass is unchanged and every size-$k$ read is indistinguishable. On a size-$b$ set the change is

$$
\epsilon\,\frac{k-b}{k-1}\sum_{i\in S} a_i .
$$

The maximizers can be opposite at every other nontrivial budget. The choice of top five can be perfectly informed by five-record logs in the population even while a three-record read is systematically wrong.

For the converse, fix a size-$(k-1)$ set $R$ avoiding $i$. Then $F(R+i)-F(R)=p_i+\sum_{j\in R}p_{ij}$. If a perturbation vanishes on both sizes, swapping one element of $R$ shows that all incident edge changes for $i$ are equal. Symmetry makes this a common constant $c$. All singleton changes equal $-(k-1)c$, so the size-$k$ change is $-\binom{k}{2}c$ and forces $c=0$. This argument uses $F(\varnothing)=0$. It fails with general baseline rewards. We do not claim novelty for polynomial nonuniqueness on a slice. See [Filmus and Mossel](https://yuvalfilmus.cs.technion.ac.il/publications/papers/?id=1364).

## Estimating interactions from a single logged outcome

Uniformly sample five of ten real and two empty positions. Let $Z_i,G,H$ be inclusion indicators for a record and the two vacancies. With a fixed baseline $b$, set

$$
U_i=(Y-b)(Z_i-(G+H)/2),\qquad
V_{ij}=(Y-b)\left[Z_i Z_j-(G+H)(Z_i+Z_j)/2+GH\right].
$$

Condition on $T$ with $m$ members inside the pool and none outside. Before conditioning on success both contrasts have zero expectation by exchangeability, so the baseline does not affect their means. On success the remaining positions are exchangeable. If a tested member is unnecessary, swap it with its paired empty position in each product of differences. Terms cancel. If every tested member is required the contrast is one exactly when the paired empty positions are absent (averaged over the two assignments for a single member). Thus the expected order-$r$ signal on required members is $\binom{12-m-r}{5-m}/\binom{12}{5}$, with impossible events assigned zero. The same proof works for more positions and higher orders. This does not make labels of different sizes equally influential.

**No extra randomness survives.** For $l=\sum_i Z_i$, $G+H=5-l$ and $GH=[l=3]$. All targets can be computed from the real mask and the one bit. Replacing empty positions with direct sampling of three, four or five records with probabilities proportional to $\binom{10}{l}\binom{2}{5-l}$ gives the same experiment. No single-record ranking learned by within-query centered least squares can distinguish this target from $(Y-b)(Z_i-l/10)$.

**What can still change a decision?** Within-query pair centering removes constants. Replacing the vacancy average by the mean real inclusion changes the remaining contrast by $(Y-b)(l/10-(5-l)/2)(Z_i+Z_j)$ up to a constant. On a size-$k$ decision this adds a multiple of $(k-1)\sum_{i\in S} Z_i$. It can modify the relative weight on individual records. After projecting out all additive row and column effects the two interaction estimates agree exactly. Thus a performance difference between these contrasts alone cannot demonstrate recovery of a new pair interaction.

When $|T|\le 2$ for every feasible support, $E U_i=(210p_i+84\sum_j p_{ij})/792$ and $E V_{ij}=56p_{ij}/792$. Inverting these moments gives an unbiased, potentially noisy score for any fixed slate, proportional to

$$
\sum_{i\in S} E U_i -1.5\sum_{i\in S,j\ne i} E V_{ij}
+3.75\sum_{\{i,j\}\subseteq S} E V_{ij}.
$$

Here the middle sum counts internal edges twice. Fit each moment before applying this linear contrast. Removing the within-question mean from each prediction changes only a common constant for fixed output size. When three or more records can be necessary, the inverse is misspecified. In particular one observed success on three records is compatible with seven different nonempty required subsets. A separate likelihood model uses a simplex of singleton, pair and failure probabilities to impose coherence.
