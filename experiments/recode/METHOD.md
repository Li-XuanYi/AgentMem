# Writing memory before its credit target exists

An old randomized decision A ∈ {−1,+1} has an outstanding signed receipt Y.
The original context is gone. The same work object will pass through other
tasks, yielding a stream of ordinary observations w. A separate population
of new tasks may reveal a systematic prediction error. A new concept here
is a signed multiplier g(w) of the old credit. Its sign identifies two
cohorts with opposing error and its magnitude weights them. We want the
aggregate E[A Y g(w)]. The program does not reconstruct any deleted trace.

The memory manager can do three things.

1. Fit a seed error table on separate cases and compile a single early
   update that reserves the ability to support an entire family of changes.
2. Forget each observation as it is read. The only persistent private
   state of a pending task is a bit, initially A. Each update can be any
   binary stochastic kernel. Its private randomness expires at that step.
3. When later cases identify a new residual table, test whether it can
   still be measured. Generate the remaining updates and a calibrated
   multiplier, or return a witness of incompatibility. On settlement use
   the last bit times Y divided by the gain. Discard the bit.

This uses real infrastructure beyond the bit. A stable object associates a
receipt with the correct pending slot. A shared clock, common program, and
public query are available. There is no per-record plan identifier, shared
random schedule, retained seed, or access to the past bit. Updates cannot
change the observations or Y. The new table is learned independently of
these private random draws. All statements apply to the declared support,
including both assignments at each word. The conditional mean requirement
is stronger than an unbiased average under one historical distribution.
It allows arbitrary drift of the old receipt distribution. A causal reading
requires an appropriate randomized decision and pre-treatment modifiers.

## A compiler and a deadline

Fix a finite support with equal-length words and nonzero targets |g| ≤ 1.
For a finite menu the query is named after r symbols. Require

    E[B_final | A,w,q] = A λ g_q(w)               (0 < λ ≤ 1).

For each possible symbol and time, share a kernel before r and permit
query-specific kernels thereafter. A final scalar update can be folded
into the final step or appended if r equals the word length.

A binary kernel sends a conditional mean m to b + s m with |s| ≤ 1.
Subtracting the two initial signs and halving eliminates every intercept.
Thus the product of slopes along each word must equal λ g_q(w).
Conversely keeping the bit with probability (1+s)/2 implements a slope
with zero intercept. This reduction covers all private binary kernels.

With N the word by parameter incidence matrix, solve sign parity over
the binary field and minimize η over nonnegative x,η subject to

    N x − η 1 = −log |g|,     λ = exp(−η).

The columns label update sites. The solution determines the new memory
and the credit multiplier jointly. Parity inconsistency produces a set
of requests whose product has the wrong sign despite even site counts.
Revealing earlier permits ignoring the extra information. Hence feasible
reveal times are an initial interval for every gain threshold. A zero
computed at a late cut concerns this uniform one-bit contract only.

This part uses established ideas on [width-two branching programs](https://www.cs.sjsu.edu/faculty/pollett/papers/ic05.pdf),
[signed tensor completion](https://arxiv.org/pdf/2009.10533),
[higher-order completion](https://arxiv.org/pdf/2408.05431)
and [bounded monomial images](https://arxiv.org/abs/1202.4333).
A fixed menu can be represented by sparse completion with the query
encoded in later coordinates. The harder design question below has
no finite menu supplied to the writer.

The row and column equivalence relation and alternating-cycle technique
have precedents in [Diliberto and Straus](https://msp.org/pjm/1951/1-2/pjm-v1-n2-p04-p.pdf).
Choosing a writer before uncertainty resolves and then adapting its
continuation follows [adjustable robust optimization](https://www2.isye.gatech.edu/~nemirovs/MP_Elana_2004.pdf).

## Which future concepts can share a bit already in circulation?

At a cut, let P(w) be the product already committed, nonzero everywhere.
An unseen nonzero target g is serviceable at some positive gain exactly
when g/P is a product of signed functions of the remaining individual
observations, up to a constant. Necessity follows by subtraction. For
sufficiency divide each remaining factor by its maximum magnitude and
adjust the scalar gain down if necessary. The rule also covers a constant
ratio at settlement. In particular, if one seed is serviceable, the full
set of serviceable targets consists of this seed times the multiplicative
group of suffix products, restricted to the target range. Any choice
that serves the seed supports the same future edits at some positive gain.
Their achievable precision can differ.

## A sharp price for future revisions without a list of targets

An early tool shows a transient pair (i,j) in a full m by n rectangle.
The query is then revealed. Later tools expose i and j separately.
No early pair can be queried again. Each signed target entry has magnitude
in [δ,1], with 0 < δ < 1. The seed fixes a class. A future table is
compatible if its entrywise ratio to the seed is a signed outer product.
A failed two-by-two minor gives four concrete conflicting cases.
The class allows all row and column sign flips and continuous magnitude
changes within the box. Every single target known early attains gain one.

**Claim.** For k = min(m,n), the worst class has optimal guaranteed
gain δ^(1−1/k). This covers the continuum of future targets, before
any list or particular revision is known.

**Construction.** Write H = −log |seed| and L = −log δ. The possible
cost tables h are H plus arbitrary row and column offsets, restricted
to [0,L]. Let ℓ be the entrywise minimum over this polytope. Fit an early
cost x in the same affine space, minimizing η ≥ 0 subject to

    0 ≤ x ≤ ℓ + η.

Use the seed signs and early magnitude exp(−x). For any later target h
the remaining costs h + η − x are nonnegative and additive across rows
and columns. A nonnegative additive table on a full rectangle admits
nonnegative factors in log coordinates by shifting the smallest row
offset to zero. The signs also separate. Conversely, any bit serving
the class must have a nonzero early slope at each pair. Its negative
log must be in this affine space and satisfy the same inequalities.
The construction is optimal. The implementation computes ℓ by one LP
per cell. After the early write it can measure a new target using only
one pivot row and column of the ratio, with gain min(1,1/max|g/P|).

**Upper bound on cost.** Suppose m ≤ n. For each row i there exists a
feasible h attaining all column minima in that row at once. Express the
offsets as u_a − v_b. Fix u_i = 0 by a common shift. The box constraints
are difference constraints, hence closed under componentwise maxima
of the potentials. Take the maximum of one optimizer per column.
This maximizes every v_b simultaneously, attaining the desired row.
Average these m feasible tables. Each cell is at most
ℓ_ij/m + (1−1/m)L. This is feasible for η = (1−1/m)L. Transpose for n < m.

**Matching obstruction.** On a k by k square use k possible targets

    h_q(i,j) = L 1[(i−q mod k) > (j−q mod k)].

Rotating the order changes the comparison by row and column offsets.
Every cell has minimum zero. Any early x must have the same sum on
the cyclic subdiagonal minus the sum on the diagonal as h_0, namely
(k−1)L. But 0 ≤ x ≤ η implies that contrast is at most kη. Extra
rows or columns can duplicate existing ones. This proves sharpness.
For k ≥ 2, waiting until after the separately observed i to reveal q
can make positive gain impossible, since the ratio between two shifts
depends on i even at a fixed j.

**Longer streams.** Concatenate B independent blocks on the full product
support. Stream all early pairs before any query, then all separate
coordinates. Allow every combination of the k shifts and take the product
of the B target values. The exact gain is δ^[B(1−1/k)]. Concatenating
the plans gives achievability with the same bit. For necessity the total
early log cost is a sum of block functions, by the binary-kernel argument.
Fix the other blocks and take the same cyclic contrast in one block.
Every block has maximum cost at least (1−1/k)L. A word can attain all
block maxima at once and a query can have target magnitude one there.
Consequently η is at least their sum. A bounded receipt gives a vote
bounded by 1/λ, so a weak gain can be prohibitively expensive.

## What remains outside the contract

Zero entries, task-dependent hidden clocks and shared random programs can
change these results. For instance a public randomized program per record
can mix distinct factorizations. Storing the pair or reading it again
after the query also removes the obstruction. The compiler takes the
observation interface as given. It does not invent a tool vocabulary or
learn semantic concepts from natural language. The proof concerns exact
expectations. Estimated goals can be wrong yet compatible. Finite precision
and out-of-support inputs need separate validation. A deployed manager
must track the total number of active jobs and the cost of shared tables.

For |Y| ≤ 1, a fixed compatible fitted table with entrywise error at
most ε changes the aggregate by at most ε, by the triangle inequality.
For instance a true constant .5 and fitted constant .75 are both compatible
with an all-ones seed. If AY is always one the bias is .25. The compatibility
check cannot diagnose this error. Independent calibration is still necessary.
