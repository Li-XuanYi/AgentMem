# Learning which histories cannot share a write

A proposed measurement result for a finite model. The strongest restriction is that
a training job may report its assigned intervention, its exogenous length and one
terminal bit. The learner does not see the event sequence, the terminal memory
value or the realized action. If it can retain those cheaply, use the [direct
control](README.md) first.

## What is identified

At a compression boundary a draft changes one of four sandbox decisions.
Let $x_t$ index the affected role. A local query asks if the old and new
decisions disagree on any member of a selected set. This interface is given.
The new state is written immediately and the comparison is discarded.

For each exogenous length $t$, the $N=4^t$ histories are uniform. Two candidate
bindings have mean terminal returns $\mu_+(x),\mu_-(x)$. The target is
$\Delta_x=\mu_+(x)-\mu_-(x)$. Conditional on the path, the trial plan affects
reward only via the final binding. The policy must not change future events,
termination or tool access. These assumptions are substantive.

One estimator uses a product of local signs. A mask $u_i$ chooses a subset
through the parity of the shared bits of $u_i$ and $x_i$. Write the product of
these signs as $\chi_u(x)$. The difference in average reward between using
$\chi_u$ and $-\chi_u$ as binding policies is

$$d_u=N^{-1}\sum_x\chi_u(x)\Delta_x,\qquad
\Delta_x=\sum_u\chi_u(x)d_u.$$

This is ordinary Walsh inversion, related to [full-bandit group measurements](https://proceedings.mlr.press/v117/rejwan20a.html).
Each local sign is consumed at the boundary. For independent samples of size
$m$ per arm, Hoeffding and a union bound over 84 paths give the simultaneous
radius $\sqrt{64\log(168/\alpha)/m}$ for lengths 1 to 3. The bound is for
one fixed run, not optional stopping across runs. A raw estimate can exceed 1.

## An interruption-consistent measurement plan

Limit the fraction of histories that deviate from the default binding to
$\rho=1/4$ for **each fixed plan at each fixed time**. This is an experimental
allocation, not a bound on user harm or the chance of ever deviating.

Use the field with four elements. Draw a uniform threshold $b$ once. Set
$m_1=x_1$. At each $t>1$, independently restart with probability $3/(4^t-1)$
by writing $m_t=x_t$. Otherwise choose a uniform field element $c$ and write
$m_t=m_{t-1}+cx_t$. Use the alternative binding exactly when $m_t=b$.
Plan randomness is independent of every event. The plan ID is billable.
Restarts are for the experimental register only, never a deployment rule
for discarding a user's binding.

**Prefix law.** Let $r_t=(4^t-1)/3$. A normalized nonzero direction is a
vector whose first nonzero coefficient is 1. There are $r_t=4r_{t-1}+1$
such directions. The new one with only the last coordinate nonzero is
drawn with probability $1/r_t$. Each extension of an older direction has
probability $(1-1/r_t)/(4r_{t-1})=1/r_t$ by induction. The threshold stays
uniform and independent. At any fixed time the alternative sets are
therefore uniform affine hyperplanes $H$. For a fixed plan, exactly $N/4$
histories lie on its hyperplane. No horizon is needed by the writer.

**Inversion.** Let $d_H=N(E[Y\mid H]-E[Y\mid\mathrm{default}])$.
Then $d_H=\sum_{x\in H}\Delta_x$. Each point appears in $r=(N-1)/3$
planes and each pair in $\lambda=(N/4-1)/3$ planes, by counting directions
orthogonal to the difference. Thus $T=\sum_H d_H/r=\sum_x\Delta_x$ and

$$\Delta_x=\frac{\sum_{H\ni x}d_H-\lambda T}{r-\lambda}.$$

The default arm is an additional cost. The code checks the two incidence
counts and recovers effects by exact arithmetic at the population level.
For unknown nonuniform path masses $p_x$ the same inversion returns
$Np_x\Delta_x$. It can preserve the sign under full support, but it cannot
separate frequency from magnitude. If the first role occurs with probability
0.7, some first-step plans deviate on 70% of jobs. A stop chosen after
seeing the register can also break the fixed-time guarantee.

## Local bound and when experimental forgetting is necessary

Consider independent plans in a local Bernoulli model with known default
mean $1/2$ and alternative mean $1/2+\Delta_x$ at $\Delta=0$.
Project onto the $N-1$ dimensional subspace orthogonal to constants via $P$.
For one assigned trial set $H$ the conditional success derivative is
$\mathbf{1}_H/N$. Its centered information matrix is
$4P\mathbf{1}_H\mathbf{1}_H^\top P/N^2$.
For $h=|H|/N\leq\rho$, its trace is $4h(1-h)/N\leq4\rho(1-\rho)/N$.
The smallest eigenvalue of the **mean** information on this subspace
cannot exceed $4\rho(1-\rho)/(N(N-1))$. Equal point and pair counts give
a scalar matrix on that subspace, so the online design reaches the bound
simultaneously at every independent interruption length. This is per
intervention trial, excluding separate default calibration. It does not
imply finite-sample superiority.

For the next claim restrict each fixed plan to a four-state register
uniform on uniform prefixes. The binding is read solely from the new
register and the plan. If each update for a fixed incoming symbol is a
permutation, the register is conditionally uniform given that symbol.
Such a plan has zero projection onto the three contrasts of the newest
symbol alone. An optimal design must supply exactly $3/(N-1)$ of its maximal
trace to those contrasts. No plan contributes more than the whole trace.
Thus the probability of selecting a plan with some noninjective update
is at least $3/(N-1)$ for $t>1$. The restart construction attains it.
Extra registers, symbol-dependent side outputs and nonuniform old states
fall outside this lower bound.

## Deploying an executable test

Assume a stationary deterministic response machine with at most four
reachable states after the first event and nonzero effect signs. Form the
profile of a prefix from its signs under the empty suffix and the four
one-event continuations. If all four first-event profiles differ, they
account for all states. Append one event to each representative and look up
its profile. This uses paths of length at most three and identifies every
transition by induction. This step uses classical [distinguishing suffixes](https://doi.org/10.1016/0890-5401(87)90052-6).

Choose a single continuation that makes the current and future signs
jointly injective, maximizing the weakest estimated first-prefix margin.
Reject if none exists. The two signs are the deployed code. The preimage of
each bit through each transition gives a sandbox subset query. Its answer
writes that bit. A merge proposing the same current action but the opposite
future sign is rejected with the selected continuation as witness.
Comparing the original code directly is equally effective in this toy.

The four-state bound is an assumption. The fifth-state example in
[audit.py](audit.py) gives identical short observations but changes 16
of 256 length-four decisions. A structural mismatch of this kind cannot be
detected from the short table alone.
