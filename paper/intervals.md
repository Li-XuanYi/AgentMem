# When adding memory loses evidence

## The cost of writing too much

Consider an assistant that sees a stream of sessions and a later question. Before the question is known, it must evict records irreversibly. At read time it sends the five highest-scoring survivors. A loss is possible at two different places. The last necessary piece of evidence may have been evicted. Alternatively, all the evidence may have survived but too many competing records outrank its weakest piece. We ask whether supervision for these two events produces a better writer than predicting which turns will be cited.

This is a study of **reference coverage**. We assume one nonempty set of indispensable records per question, a ranker whose relative order is unchanged by deletion, fixed tie breaking and a top-$k$ read. Alternate evidence, length-dependent packing and answer generation are outside this model. Our second reader deliberately violates the stable-order assumption.

## A single working interval

For a question with $g\le k$ requirements $G$, let $D$ be all non-required records ranking above the worst member of $G$. Write $d=|D|$, $b=k-g$ and $o=n-g-d$. The last required record has rank $g+|S\cap D|$ whenever $G\subseteq S$. Thus the exact coverage bit is

$$
v(S)=[G\subseteq S]\,[|S\cap D|\le b].
$$

On any path that adds one record at a time, coverage starts at the last arrival from $G$ and stops at arrival $b+1$ from $D$. If that competitor already arrived there is no successful prefix. The probability that **some** prefix of a uniform random order works is $\binom{\min(k,g+d)}{g}/\binom{g+d}{g}$. Among the $g+d$ relevant positions all requirements must land within the first $k$. The other records have no effect on that event. If $g>k$, all coverage values are zero.

### The average over paths also has one peak

An average of interval indicators can have multiple peaks. Here the uniform random prefix of length $m$ has success probability

$$
f_m=\frac{\sum_{j=0}^{b}\binom{d}{j}\binom{o}{m-g-j}}{\binom nm}.
$$

**Claim.** This sequence is unimodal for each individual question, allowing ties. We make no such assertion for arbitrary weighted admission or an average over different questions.

**Proof.** Let $\alpha_m$ be the probability that adding a specified required item completes a uniform $m$-subset of its peers, and $\beta_m$ the probability that adding a specified blocker destroys success. Conditioning on the next arrival gives

$$
n(f_{m+1}-f_m)=g\alpha_m-d\beta_m .
$$

If $d\le b$, there can be no loss. Otherwise, with common denominator $\binom{n-1}{m}$, the numerators of $\alpha_m,\beta_m$ are

$$
\sum_{j=0}^b\binom{d}{j}\binom{o}{m-g+1-j},\qquad
\binom{d-1}{b}\binom{o}{m-g-b}.
$$

Before $m=k$ the negative term is zero. For $u=m-k$ from zero to $o$, their ratio is a nonnegative sum of terms proportional to $\binom{o}{u+r}/\binom{o}{u}$ with $r=b+1-j\ge1$. Each ratio decreases until it is zero, by the product formula for binomial coefficients. Thus the difference changes sign at most once from positive to negative. After $u>o$ both terms vanish. This proves the claim.

The formulas permit exact training credits for a reference number of surviving records. They are size-conditioned marginal contributions. Uniform weighting over all sizes gives the Shapley value. The positive credit averaged over sizes equals the probability of ever succeeding divided by $g$, by symmetry of the last requirement. If $d>0$, total negative credit equals that probability minus $v([n])$. Related [nearest-neighbor valuation](https://arxiv.org/abs/1908.08619) already exploits order to compute Shapley values efficiently. The claim here concerns a conjunctive coverage bit. We do not claim to have introduced marginal contributions.

## What requires a coordinated eviction?

At one session boundary let a provisional archive be $S$. A proposed change admits $a$ and evicts $r$. For an old question the residual after both individual gains is

$$
I(a,r)=v(S-r+a)-v(S+a)-v(S-r)+v(S).
$$

This is the second finite difference in the two edit directions. A failed question can be repaired by the swap with neither single edit sufficient **exactly** when it lacks one required item, $a$ is that item, $S$ contains $b+1$ blockers, and $r$ is one of those blockers. Necessity follows since the only repair made by a deletion is to lower the blocker count and the only repair made by an insertion is to close a missing requirement. Sufficiency follows by substitution. This test is per question. Zero **net** single-edit scores over several questions can hide positive and negative changes that cancel.

A positive residual alone need not be a repair. For example, a previously successful question can be broken both by evicting a requirement and by adding a blocker. The residual is positive because the combined loss is one, not two. We therefore retain both individual scores in the decision and count strict joint repairs separately.

### A minimal practical warning about batching

Take a two-record read with stored records $\{2,3,4\}$. Three questions have requirements $\{2\}$, $\{0,4\}$, $\{1,3\}$ and score rows over columns 0 through 4 as follows.

| Question | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| First | 4 | 3 | 2 | 1 | 0 |
| Second | 3 | 1 | 0 | 2 | 4 |
| Third | 1 | 3 | 0 | 4 | 2 |

Originally only the first question succeeds. Exchanging 3 for 0 or 4 for 1 individually raises the count to two. Doing both leaves no success. The two incoming records push 2 out of the first read while each eviction removes evidence needed by the other's repair. Disjointness in record IDs does not imply disjointness in downstream questions. A [direct test](../tests/test_intervals_credit.py) checks all four states.
