# Using a pending credit estimate as working memory

## The architecture and its contract

An older task has a pending scalar score. An immutable reader interprets
every physical slot i as a distinct value v_i in increasing order. There
are K possible starting scores at consecutive internal slots. The rest
of the score grid may be used for settlement. The reader can interrupt
after any update. Every new input x and every reachable slot must satisfy

    E[v(next slot) | current slot i, x, past] = v_i.

An agent may change the distribution of the old score while a request is
outstanding. The old score process is a bounded martingale, so bounded
stopping times preserve the starting mean. This protects expectations
only. It does not preserve individual old labels, threshold decisions,
conditional means after selecting on the new slot, or arbitrary products
with a dependent future reward. A fixed score reader that must remain
unbiased under interruption is a substantial premise.

A stream of new tasks supplies events. At each public clock tick, require
exact decoding of a vector of current credits from the same slot. It may
be empty. No other per-stream mutable state survives. The code tables are
shared. Arbitrary distributions are allowed for an update. All input
continuations are admissible independently of the starting score and
private coins. New credit outputs are functions of the event history.

In the executable study we observe action contrasts at a delayed query.
Group prefixes backward by their due credit vector and the identities
of their children under each event. This generates the minimal layered
machine for all future credit requests. Its classes can split long before
the first nonzero output and coalesce as obligations expire. No graph of
semantic relations is provided. The compiler creates a joint stochastic
update and a new decoder by deciding which physical score values will
represent each class. It can reject a proposed request if it cannot fit.
This is synthesis from a specified response interface. Discovery of
useful interventions and statistically valid new labels is a separate issue.

## Exact conversion to a capacity problem

Take a reachable minimal layered machine with classes C_t and directed
event edges between consecutive layers. A placement assigns distinct
nonnegative integers to classes in the same layer, starting at zero.
Along every directed edge the integer must be nondecreasing. Let D be
the minimum possible maximum integer over all placements.

**Theorem.** With K possible consecutive starting scores, the minimum
table size is K + 2D, when the initial interval can be placed freely.
For a fixed interval there must be at least D slots on each side.
Changing the spacing of the strict score grid does not change capacity.

*Necessity.* For each class take the union of all physical states it can
reach over histories, starting scores and private randomness of positive
probability. Distinct classes in a layer have disjoint supports. If they
shared a slot, some common continuation would require different outputs
from the same physical state. Along any event edge the child's minimum
slot is no greater than the parent's minimum. Otherwise rounding the
parent's minimum to a larger mean would be unavoidable. The maximum
moves in the opposite direction. Thus distances of the class minima
below the smallest starting slot are a valid placement. Maxima above
the largest starting slot give a second one. Both margins are required.
This permits arbitrarily many physical copies of each logical class.

*Sufficiency.* For each class at distance d give its decoder the two
slots d below and above the initial interval. These endpoints are
disjoint across the layer, with a possible singleton for d=0. Every
child bracket contains its parent bracket. To represent a new concept
at endpoints a,b, choose the upper with probability
(v_i−v_a)/(v_b−v_a), retaining the slot for a singleton. A common
decoder needs only the slot and clock. Induction proves exact decoding
of all required new outputs and continued old conditional correctness.

The compiler enumerates within-layer orders. Given one order and previous
placement, place each class at the maximum of its parent distances and
one above the preceding distance in the order. Every larger placement
for this order is dominated. Pareto prune after each layer, then recover
a witnessing path. The exhaustive mode is for small widths. The core
abstraction and the mean-preserving rounding primitive are standard.
The result of interest is the two-way conversion from an interruptible
old score and a learned credit machine to an exact space constraint.

## Precision at the same capacity

Only the extrema are mandatory. Interleave labels in the remaining
central interval and round to the closest legal bracketing pair.
The class hulls still contain all parent states. For a fixed label
assignment this minimizes one-step variance, by convexity of the
piecewise linear interpolation of the squares of legal score values.
For a bracket a,b the conditional variance is
(v_b−v_i)(v_i−v_a). Orthogonality of martingale increments makes the
expected sum of these costs equal the final mean squared displacement.
One-step optimality does not imply minimum final variance.

## Long streams and deadlines

For one new binary label per step, let the latest W labels remain due
after each write. Each label is an independent input in the sense that
every sign sequence is possible. For H = qW + r with 0 ≤ r < W,

    D = q(2^W − 1) + 2^r − 1.

From the current deepest node the next W steps reach all 2^W live
configurations. They must have distinct distances no smaller than that
of the node. Repeat from the new maximum, including the last r steps.
For equality, give birth t (zero-indexed) weight 2^(t mod W). The
distance is the sum of weights of all expired labels and the weights
of positive live labels. Expiration cannot decrease it. Active weights
are distinct powers of two and the total of all weights is the bound.
Rolling reads the live signs from this integer and samples using the
same bracket without materializing a table per step. Numeric range
and private bits still grow with the horizon. There is no claim of
unlimited exact writing at fixed width.

This schedule is closely related to [asymmetric buffer codes](https://www.paradise.caltech.edu/papers/etr083.pdf)
and [flash rewriting](https://arxiv.org/abs/1210.7515). The clock is
public here. The monotone integer is a derived certificate of an
unbiased stochastic process whose physical index can move both ways.
Other ingredients include [martingale quantization](https://arxiv.org/abs/2012.10370)
and [reward abstraction](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008317).

## Multiple old credits, one expiring new bit

Let the old slot vectors be distinct. Require a fresh binary label
at each step, with the preceding one already retired. The possible
starting slots for h writes are exactly those remaining after h rounds
of removing all vertices of the current convex hull. At each backward
step a vertex cannot move while preserving its vector mean and thus
cannot support both new outputs. Every other slot can either stay
or round to a distribution on the hull vertices with the same mean.
Color the two sets differently. This works simultaneously from every
remaining slot. The continuation works from the entire previous set
by induction. Discard vertices only, including all of them when only
one or two distinct points remain. Repeated identical old values or
a writable old decoder can invalidate these resource bounds.
