# When a Wrong Answer Is Enough to Recover

*An exact memory bound for cumulative counting with binary feedback · Working paper*

## Abstract

How should an agent use a fixed number of states when it is told whether each answer was correct? For a uniformly shuffled balanced binary stream we give the optimal expected number of correct cumulative counts among controllers whose state identifies the time. The construction attains every individual decision bound simultaneously. After a mistake it discards its prior code and writes one address determined by the stage and the current value. A second bound proves that without correctness feedback no controller in the same class can match this result on three budgets in POPGym CountRecallEasy. At seven bits every layered controller attaining the optimal mean return completes only 0.478% of episodes without error. A feasible controller with lower mean return completes 1.567% without error. Optimizing average performance can therefore conflict with keeping a long task intact.

## 1. A mistake and a choice of what to remember

After observing card 27, a seven-bit controller has made one of two predictions for the running number of ones, 13 or 14. If it is wrong, both numbers are excluded. The controller had different codes for those two possibilities and would have answered correctly on either. The actual count could be far from either guess. The only counts outside that pair that can enter the next decision's highest-probability sets are 12 and 15. Both have the same remainder modulo three. The controller writes local code zero.

If card 28 is zero, its three most likely preceding counts are 13, 14 and 15. If it is one, they are 12, 13 and 14. In each case the relevant endpoint can be decoded from zero. The agent might still be wrong. For example, seeing zero does not rule out 12. The guarantee is that the controller covers all three highest-probability counts whenever they occur. It can achieve this at every step with no extra history.

![A shared address after a mistake and the exact seven-bit tradeoff](../docs/research/recovery/reentry.png)

*Figure 1.* The counts in the right panel refer to the state before card 28. The actual prediction includes the new card. The two controllers in the lower panel use the same active-state budget.

## 2. Information and budget

A length-$2n$ string $V$ contains exactly $n$ zeros and $n$ ones in uniform random order. An independent stream asks for either color. At time $t=0,\ldots,2n-2$, let $X_t$ count the ones strictly before the current observation. The controller sees $v=V_t$ and query $q$, then answers the requested count including $v$. For $q=1$ the correct answer is $X_t+v$. For $q=0$ it is $t+1-X_t-v$. The environment returns one bit of correctness. The last card is dealt after the last scored answer.

A controller has disjoint state sets of sizes $k_t\ge1$ before observing each card, with $\sum_t k_t\le K$. Its stored address thus identifies both stage and local code. There is no free clock. The current input and action are available until their feedback is processed. Only the resulting address persists. A fixed program or lookup table is accounted for separately. We optimize over this layered class, which includes randomized policies with independent coins. We index the random tape by stage, assigning an independent source to each stage before play. A data-dependent random-tape cursor would count as additional state. Controllers that reuse an address across stages without identifying time, or have extra external records, are outside the theorem.

Let $D=\binom{2n}{n}$ and $L=2n-1$. If $C$ is the total number of correct answers summed over all value strings and averaged over queries and randomization, expected normalized return is $2C/(LD)-1$. The probability of an error-free episode is a separate metric.

## 3. Exact capacity

For $j$ starting at one, define $B(m,j)=\binom{m}{\lfloor(m+1-j)/2\rfloor}$, with out-of-range entries zero. Put $c_t=\min(t+1,2n-t)$ and $g(t,j)=2B(t,j)B(2n-1-t,j)$.

**Theorem 1.** For every positive integer $n$ and $K\ge L$, the optimal total number of correct decisions in the layered class with correctness feedback is

$$
C^*(n,K)=\max_{\sum k_t\le K,\ 1\le k_t\le c_t}
\sum_{t=0}^{L-1}\sum_{j=1}^{k_t}g(t,j).
$$

Start with one address per stage. Take the largest remaining positive marginal gains until the budget runs out or all are used. The resulting value is attained by a deterministic controller without policy search. All wrong answers at a given stage and value use the same successor address.

### 3.1 Per-decision converse

Fix all queries and a random tape independent of $V$. For fixed $t,v$ a controller can give at most $k_t$ different answers. A particular preceding count $x$ accounts for

$$
m_{t,v}(x)=\binom{t}{x}\binom{2n-t-1}{n-v-x}
$$

value strings. Since the required answer is one-to-one in $x$, at most the sum of the $k_t$ largest masses can be correct. This argument allows arbitrary dependence on earlier answers and their feedback.

For $v=0$ write $p(x)=m_{t,0}(x)$. Comparing mirror entries gives

$$
\frac{p(x)}{p(t-x)}=\frac{n-t+x}{n-x},\qquad
\frac{p(t-x)}{p(x+1)}=\frac{x+1}{t-x}.
$$

Use these ratios only when their denominators and compared masses are positive. For $x\ge t/2$ the order starts at the center and alternates right then left. The first comparison is strict for different mirror points and the second is strict. The support is an interval. When truncated, the rightmost unpaired point is included before the zero tail. The other value reverses the order by reflection. Equivalently, the top $k$ preceding counts form the integer interval

$$
S_t(v)=[a,a+k-1],\qquad a=\lfloor(t+2-k-v)/2\rfloor.
$$

This formula for $1\le k\le c_t$ also follows by substituting the centers in the two binomial factors. Their row lengths have opposite parity. At rank $j$ their product is $B(t,j)B(2n-1-t,j)$ for either value. Hence the summed rank contribution is $g(t,j)$. The marginal gains decrease strictly within each positive row. Selecting the largest available marginal gains therefore solves the relaxed allocation problem. Extra zero-mass addresses are unnecessary.

### 3.2 How quickly can an optimal layer grow?

Let $s=2n-1-t$, $a=\lfloor(t+1-j)/2\rfloor$ and $b=\lfloor(s+1-j)/2\rfloor$. When the lower-layer entry on the left is positive,

$$
\frac{g(t+1,j+1)}{g(t,j)}
=\frac{t+1}{t+1-a}\frac{b}{s}<1.
$$

The first factor is strictly less than two because $a\le t/2$. The second is at most one half. If a positive rank $j+1$ is selected at the next layer, rank $j$ is selected at the current one. Thus every positive-gain optimal allocation obeys $k_{t+1}\le k_t+1$, including ties between layers. This is the link between an allocation that ignores causality and a controller that must respect it.

### 3.3 A single destination after an error

Define $H_t=S_t(0)\cup S_t(1)$. Before seeing $V_t$, we require the local address to equal $X_t\bmod k_t$ **only if** $X_t\in H_t$. Outside this set the address is unconstrained. Given $v$, decode the unique $x\in S_t(v)$ with this remainder. Answer with $x+v$ or its complement. A correct answer determines the new count exactly, so store $(x+v)\bmod k_{t+1}$.

On a mistake, the induction hypothesis excludes the entire set $S_t(v)$. The only new counts whose addresses matter immediately are

$$
E_{t,v}=H_{t+1}\setminus (S_t(v)+v).
$$

Let $k=k_t$ and $j=k_{t+1}$. The two intervals have endpoints

$$
H_{t+1}=[\lfloor(t+2-j)/2\rfloor,\lfloor(t+1+j)/2\rfloor],\quad
S_t(v)+v=[\lfloor(t+2-k+v)/2\rfloor,\lfloor(t+k+v)/2\rfloor].
$$

Since $k\ge j-1$, at most the left and right endpoints of $H_{t+1}$ can remain uncovered. If $t-j$ is even, $v=0$ covers the left endpoint and $v=1$ covers the right. If $t-j$ is odd, the endpoints are exactly $j$ apart. In either case the uncovered set occupies at most one residue modulo $j$. Write that residue on every mistake, or zero if the set is empty. At the final step no further address is needed.

The invariant holds initially with count zero. Both updates maintain it, and the action is correct exactly on the top set for every possible history. This proves Theorem 1. A fixed width allows an even simpler solution by carrying the count modulo that width. When widths change, the old remainder generally fails to determine the new one. The feedback construction resolves this problem.

**General sufficient condition.** The same induction works with an arbitrary latent variable and deterministic updates. For each current observation choose a set on which distinct latent values require distinct answers. Require that the code is injective on that set, that no outside value can yield the same correct answer as a chosen value, and that all possible missed values that enter next-step coverage have the same next code. Correct feedback identifies the chosen value and a miss permits a common destination. These conditions need not hold for a general agent. The binary stream supplies a setting where the sets are optimal and the condition can be proved.

## 4. A bound for every feedback-blind layered controller

Fix $t\le u$, a complete independent query stream, the controller's random tape and the common block of values from $t$ through $u$. Without correctness feedback the answer at $u$ is determined by the code before $t$ and this block. That answer can be correct for only one preceding count. With $\ell=u-t+1$, define

$$
F(t,u,k)=\sum_{r=0}^{\ell}\binom{\ell}{r}
\operatorname{TopSum}_k\left(\left\{\binom{t}{x}\binom{2n-u-1}{n-r-x}\right\}_{x=0}^t\right).
$$

Here the braces denote a list with multiplicity and out-of-range binomials are zero. The expected count of correct decisions for a blind policy is bounded above by

$$
U_0=\max_{\sum_t k_t\le K,\ k_t\ge1}
\sum_u\min_{t\le u} F(t,u,k_t).
$$

This permits separate best answers for every fixed block even when no single controller can realize them all. We make no achievability claim for $U_0$. In [blind.py](../experiments/recovery/blind.py) integer branch and bound fixes widths in time order. Past choices cap each future layer. Ignoring interactions between future choices leaves concave, clipped marginal gains that bound each unfinished branch. The cap $c_t$ suffices for the relaxation since fixing more values only shrinks the support. Small cases are checked by enumeration.

A shorter strictness test is available when every maximizing allocation has a step with $k_t<k_{t+1}\le t+1$. The lower endpoint of $S_{t+1}(0)$ is then at least one. All its counts lie in $[1,t+1]$ and can follow current value one. Holding the two observed values at one and zero forces a blind machine to cover $k_{t+1}$ distinct answers with only $k_t$ codes. This is impossible. The [certificate](../experiments/recovery/results/tradeoff.json) exhibits such cuts at $t=3,5,12$ for the three budgets below. We do not assert a converse.

## 5. What an optimal average forces an agent to get wrong

**Proposition 2.** At $n=26$, every layered controller with at most 128 states attaining the exact optimal expected return has the same error-free episode probability,

$$
\frac{2\,371\,013\,392\,680}{495\,918\,532\,948\,104}\approx 0.00478105.
$$

A feasible 128-state controller has error-free probability $0.01567055$ and lower expected return. Hence the two objectives have no common maximizer in this class at this budget.

*Proof.* The first address in each of 51 layers is mandatory. Of the remaining 77 increments, 76 have gain strictly above the cutoff 86,429,773,570,140. There are exactly two choices for the last increment, rank three at $t=13$ or $t=38$. The within-layer positive rankings are strict. Equality in the converse therefore forces the correct event to be exactly $X_t\in S_t(v)$ for every value string. Otherwise the bounded sum loses a positive contribution. For randomized machines the same equality must hold almost surely after fixing queries and independent randomness.

Count the strings staying in the prescribed bands by propagating surviving prefix multiplicities. Start with one empty prefix. At each step send multiplicity at $x$ to $x+v$ only if $x\in S_t(v)$. After 51 steps the remaining card is forced. Both maximizing shapes give the stated numerator. [tradeoff.py](../experiments/recovery/tradeoff.py) enumerates every cutoff tie and computes these counts independently of the controller implementation. The comparison controller is a [published transition table](../experiments/recovery/results/construct_7.json) under the key **long**, evaluated on the same population. It need not maximize the probability of an error-free episode. The claim applies to exact maximizers and does not quantify the tradeoff for near-optimal policies.

## 6. Experiments

We use unmodified [POPGym CountRecallEasy](https://popgym.readthedocs.io/en/latest/autoapi/popgym/envs/count_recall/) version 1.0.7. Each action is scored $\pm 1/51$. All policy variants receive only the current public event and query, then the scalar reward. Offline planning uses the known balanced population. The clocks are encoded in stored addresses. Lookup tables are charged separately and identical in allocated byte size across controllers at a given budget. Local state widths are logical address bits. Runtime arrays use byte or two-byte storage.

### 6.1 How the conjecture arose

Our [initial plan](../experiments/recovery/PLAN.md) tested moving an address between layers, guided by the remaining return after a memory collision. We optimized a finite policy graph using forward occupancy and backward local updates, following [policy graph improvement](https://arxiv.org/abs/2009.02164). The primary eight-bit experiment failed to separate the method from any of three controls. The base controller, one-step selection, random proposals and long-term selection produced identical tables and tied on all 4,096 episodes. Their exact expected return already reached the capacity bound. At seven and nine bits, one-step selection also matched the long-term search.

We developed Theorem 1 after inspecting these outcomes. The [follow-up plan](../experiments/recovery/M3.md) records that dependency. We froze the construction and comparison tables at [dcc48da](https://github.com/Li-XuanYi/AgentMem/commit/dcc48da) before replaying another 4,096 seeds. The second evaluator had been written locally and was committed later. The analytic claim is checked through exhaustive support and exact population calculations. Native runs check implementation.

### 6.2 Exact returns

| Live bits | Fixed residue | Best of four starting graphs after eight PGI sweeps | Exchange | Any blind policy, upper bound | Construction and optimum |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.077391 | 0.270288 | 0.273657 | 0.271790 | **0.287793** |
| 8 | 0.812312 | 0.862982 | 0.862982 | 0.855193 | **0.862982** |
| 9 | 0.999584 | 0.999870 | 0.999876 | 0.999860 | **0.999876** |

Values are rounded. The strict separation from *all* blind policies follows from the [integer bounds](../experiments/recovery/results/blind.json). It is at least 0.01600294, 0.00778955 and 0.00001622 in expected native return, respectively. This result holds under the common class restriction even with reallocation. Our PGI implementation represents one counting-oriented choice of parameterization, initialization and optimization budget. We have no proof that other PGI runs would miss the optimum.

### 6.3 Native check and consequences

| Live bits | Episodes | Mean return | All correct | All correct under exchange | Repaired / broken vs exchange |
|---:|---:|---:|---:|---:|---:|
| 7 | 4,096 | 0.287502 | 18 | 68 | 3 / 53 |
| 8 | 4,096 | 0.865072 | 2,132 | 2,132 | 0 / 0 |
| 9 | 4,096 | 0.999895 | 4,091 | 4,091 | 0 / 0 |

These are [sample outcomes](../experiments/recovery/results/reentry_native.json), not bounds. The same finite set of seeds can have a higher average than the population optimum. The seven-bit controller wins 1,899 paired returns and loses 1,390. Its perfect-episode count falls by 50. At eight and nine bits the two policies tie in each episode. Replacing every error transition by the success transition leaves the first mistake unchanged on every trajectory. Until that mistake the policies are identical. Feedback improves recovery after an error, while anticipating that recovery may also change which histories a designer chooses to preserve.

We tested every meaningful budget for $n=1,\ldots,26$, totaling 5,876 pairs of population size and budget. All reach the predicted bound. A separate enumeration replays every balanced value string at each budget for $n\le5$. See the [implementation and reproduction guide](../experiments/recovery/).

### 6.3 Subsequent comparison with public demonstrations

On 3,000 [published PPO-GRU streams](teacher-replay.md), the seven-bit
construction averages 0.297869 against 0.203359 for the archived teacher.
All actions see exactly the same exogenous value and query sequences.
The construction receives its own correctness feedback. Against the
seven-bit exchange policy it increases mean return by 0.01558, with two
newly perfect episodes and 32 that cease to be perfect. This follow-up
supports the objective conflict on a separate archive. It is not a
matched-training comparison.

## 7. Positioning and limits

[POPGym](https://arxiv.org/abs/2303.01859) evaluates learned memory systems. Its [Table 3](https://arxiv.org/pdf/2303.01859#page=27) reports 0.509 for LSTM on CountRecallEasy using MMER. Our controller knows the law in advance and uses population expected return. This is a benchmark reference only. We did not retrain that LSTM or establish an equal-training comparison. [Limited-memory card guessing](https://arxiv.org/abs/2107.03885) and [partial-feedback card guessing](https://arxiv.org/abs/2010.05059) predict cards before revelation. [Deterministic approximate counting](https://arxiv.org/abs/2406.12149) studies a different accuracy guarantee. The argument here combines conditional exact counts, a budget of disjoint stage addresses, feedback and a uniform balanced source. We claim no new general policy-iteration or resource-allocation algorithm.

The construction is an analytic specialist. It does not learn its own task grammar, handle arbitrary context compression or establish generalization across tasks. In a longer agent run the next question is which costly failures should be prevented even when later feedback permits excellent recovery. A test of that objective must count both the first irreversible failure and total downstream loss.
