# How much time is left to protect a memory?

*Theory note. Analytic results only. No benchmark result or novelty claim is attached to this draft.*

## Abstract

An agent has to keep an old instruction while logging a stream of new facts. Each error on a new fact has a price. We derive the exact best final recall less the cost of these errors for independent uniform facts, a single finite register and a known schedule. The upper bound even gives the recent reader a new decoding table at each step. A fixed decoder attains it. At a constant price, one part of the register can change its behavior near the deadline. It first allows an overwrite to destroy an old distinction, then pays to protect any surviving distinction. For a binary instruction we characterize exactly when hiding the time causes a strict loss away from price ties. The two-step case demonstrates why the initialization protocol matters.

## 1. What the register must do

Let $M$ be uniform on $[m]$ and let $X_1,\ldots,X_L$ be independent uniform elements of $[d]$, independent of $M$. We take $m,d\ge2$, $L\ge1$ and $\max(m,d)\le K<md$. An initial encoder maps $M$ to an address $S_0\in[K]$. It may use a many-to-one map. At time $t$ the writer sees only $S_{t-1}$ and $X_t$ and replaces the address by $S_t$. A recent reader guesses $X_t$ from $S_t$. A different reader guesses $M$ from $S_L$. The guesses and their correctness are never fed back. There is no retained action history. Prices $\lambda_t\ge0$ are fixed in advance.

$$
J=\Pr(\widehat M=M)-\sum_{t=1}^L\lambda_t\Pr(\widehat X_t\ne X_t).
$$

The clocked class gives the writer and recent reader $t$ for free. The stationary class uses the same writer and recent reader throughout. Both permit an arbitrary initial encoder and final reader. The register holds all mutable information across writes. Program storage is separate. The clocked result is an upper bound when timing itself costs storage. Coins are independent of data. For clocked policies we can even prearrange all random choices. For stationary policies we allow fresh independent draws from a fixed kernel or a random choice of a stationary machine at the start. A hidden timer or a correlated sequence of stage-dependent random choices cannot be supplied to a stationary machine.

## 2. The exact price of an overwrite

Write $K=qd+s$ with $0\le s<d$. Let $P$ have $q$ ones, then $s/d$, then zeros to length $m$. For each $p\in[0,1]$ define $U_{L+1}(p)=1$ and work backwards by

$$
U_t(p)=pU_{t+1}(p)+(1-p)[U_{t+1}(p)-\lambda_t]_+.
$$

**Theorem 1.** In the clocked class the maximum utility is

$$
J^*=\frac{1}{m}\sum_{j=1}^m U_1(P_j).
$$

One fixed pair of readers suffices. The writer needs only the current address, current fact and, in one part of the register, the sign of a predetermined comparison. This does not assert that a stationary writer always suffices.

### 2.1 A bound that allows changing the address meanings

Fix the random tape, then run the $m$ possible initial messages through the same sequence of facts. At a fixed fact prefix let $r$ count distinct addresses among the $m$ runs. The future is independent of this coupling. At termination at most $r$ messages are correct. After a new write the new count $r'$ cannot exceed $r$. If the recent reader returns $x$ at $c_x$ addresses, keeping $r'$ different addresses after seeing $x$ causes at least $(r'-c_x)_+$ errors among the $m$ runs. Every unsupported occupied address accounts for at least one actual error, irrespective of how many messages merged there.

We bound the sum over messages before dividing by $m$. Allow $0\le r'\le r$ even though a real machine must retain a nonempty image. Suppose the continuation at rank $r'$ is bounded by the sum of the first $r'$ terms of a decreasing nonnegative vector $u$. At the terminal stage all entries are one. The relaxed best continuation for input $x$ is

$$
\max_{0\le r'\le r}
\left(\sum_{j=1}^{r'}u_j-\lambda_t(r'-c_x)_+\right)
=\sum_{j=1}^r\left([u_j-\lambda_t]_+
+\mathbf1\{c_x\ge j\}\min(u_j,\lambda_t)\right).
$$

Indeed the increments are nonincreasing, with a downward jump after $c_x$. For $p_j=\Pr(c_{X_t}\ge j)$ we have $0\le p_j\le1$ and $\sum_{j=1}^m p_j\le K/d$, even when the decoder never returns some facts. For every $r$, filling the first entries of $p$ to one before filling later entries maximizes the weighted sum through $r$, since the coefficients $\min(u_j,\lambda_t)$ are nonnegative and decreasing. Equivalently, the partial sums of $P$ dominate every feasible vector and summation by parts gives the claim. This bound works at every prefix for every choice of the current reader.

The resulting increments $[u_j-\lambda_t]_++P_j\min(u_j,\lambda_t)$ are nonnegative and decreasing because the expression increases in both arguments. Backward induction with $u_j=U_{t+1}(P_j)$ proves the bound at all ranks simultaneously. Thus optimizing the current readout does not require assuming its future interpretation stays fixed. Averaging over the fixed tapes proves the randomized bound.

### 2.2 An online construction

A row of length $a$ uses $a$ addresses with different recent labels. When its input label is available the writer selects that address. Otherwise staying in the row costs one error and uses a fixed address of that row. The old reader returns the row identity.

If $\Lambda=\sum_t\lambda_t<1$, no positive part clips any increment. Hence $U_1(p)=1-(1-p)\Lambda$ for all $p$. Divide the $K$ addresses into $m$ positive rows of lengths at most $d$, possible by the budget assumptions. Put each old message in its own row and stay there. A fraction $K/(md)$ of recent reads are correct on average at each step. This attains the bound even though the formal zero entries of $P$ would not by themselves encode a message.

If $\Lambda\ge1$, then $U_1(0)=0$. Use $q$ full rows, and one residual row of length $s$ if $s>0$. Keep each of the first $q$ messages in its own row, and use the first row as default for surplus messages. Only message $q+1$ starts in the residual row, when present. On a covered input remain there and answer correctly. On an uncovered input compare $U_{t+1}(s/d)$ with $\lambda_t$. If larger, stay and pay for the error. If smaller, write the correct address in the default row and stay in that row thereafter. At equality either is optimal. For this message the conditional future utility while still in its own row is exactly the recurrence. All $q$ full-row messages are always correct. Surplus messages and the absorbed residual message suffer no future recent error and receive no old-message credit. This is a local writer with fixed readers, attaining the bound also when $s=0$ or $\Lambda=1$.

## 3. When the clock has value

Take constant $\lambda>0$ and $0<p=s/d<1$. At an uncovered input the strictly protective choice has continuation greater than $\lambda$. Working backward from one, each protective stage subtracts $\lambda(1-p)$. The number of strict protective stages at the end is

$$
b=\min\left(L,\max\left(0,\left\lceil\frac{1-\lambda}{\lambda(1-p)}\right\rceil\right)\right).
$$

If the ratio is a nonnegative integer below $L$, the preceding step ties. After an unprotected step the continuation is multiplied by $p$ and cannot rise above the threshold. For $\lambda=0$ retain the old message throughout. The original [review draft](../docs/research/overwrite/DEADLINE.md) used the wrong threshold. For instance, $m=2,d=4,K=7,L=4,\lambda=2/5$ admits a stationary policy with utility $4/5$ by always protecting. The old threshold incorrectly predicted a strict gap.

**Theorem 2.** Let $m=2$, $d<K<2d$ and exclude integer values of $(1-\lambda)/(\lambda(1-p))$. With $a=L-b$, the optimal stationary value is strictly below the clocked optimum **if and only if** $a,b\ge1$ and $L\ge3$. At mixed horizons a single externally supplied phase flag suffices for optimality. This flag is generated externally. The statement does not give a two-state autonomous timer.

*Proof.* When $a=0$ always protect. When $b=0$ always prioritize the recent read. Both are stationary. Suppose the schedule is mixed. Fix a deterministic stationary machine attaining the clocked optimum. Both messages must start distinct since the second increment is positive. At the first unprotected step the coefficients of ranks one and two are $\lambda$ and $U_2(p)$ with $0<U_2(p)<\lambda<1$. Hence equality forces the fixed recent decoder to cover all $d$ facts and assign exactly two addresses to $s$ of them and one to the others. Any third copy would waste positive weight.

At every still-distinct prefix equality is required for every input, by independence and positive support. On a duplicated fact the pair must occupy both correct addresses. On a singleton fact in an unprotected stage the pair must merge at the unique correct address. On a singleton fact in a protective stage it must separate with exactly one recent error. Once merged, the histories must have perfect recent answers thereafter. Finally, whenever messages remain distinct through the last step, both old reads must be correct. All these conditions follow from the strict rank comparisons and the nonnegative slack at each step of the bound.

**At least two initial unprotected writes.** After the first occurrence of any duplicated fact at step one the unordered pair is fixed. The same pair is reachable at step $a$ by using only duplicated facts and ending on that same fact. On a singleton next input the stationary update must both merge and separate this pair, which is impossible. This argument concerns the unordered pair and allows swapping the two old labels.

**One initial unprotected write and at least two protective writes.** Each singleton address is reachable after a first-step merge. Its outgoing transitions must answer all inputs correctly. For each duplicated fact the two addresses reached at step one must give exactly one correct recent read on each singleton input at step two. Moreover, a merged run from a singleton address at step one can visit one of these two addresses at step two by reading that duplicated fact. It must then answer *every* singleton correctly at step three. Therefore in each pair there is exactly one address clean on all singletons, denoted $C_e$. The other is wrong on all singletons. Every singleton address must transition to $C_e$ on input $e$.

After two steps every $C_e$ can be reached on an unmerged run by two duplicate inputs. Every singleton address can also be reached on an unmerged run by a duplicate and then its singleton input. All these addresses must then represent the **same old label** on those unmerged runs. Indeed, one common singleton at step three takes every one of them to the same address, and an identical remaining suffix would otherwise make two different required final reads coincide. At step one, each $C_e$ takes a singleton to this common label at step two. Its transition on any duplicate $f$ must likewise take it to $C_f$, the unique member of that pair with that label at step two. But both initial addresses must answer all singletons correctly. They can only be singleton addresses or clean members of duplicate pairs. Both kinds transition to $C_f$ on the first duplicate $f$, a contradiction.

**Two steps, one of each kind.** This case evades the last argument. Name the singleton addresses $H_x$ and the pairs $C_e,D_e$. Start message zero at any $C$ and message one at any $H$. On duplicated input $e$, send $C$ to $C_e$ and both $H,D$ to $D_e$. On singleton input $x$, send $C,H$ to $H_x$ and $D$ to any fixed $D$. Read message one only at $D$. The first action merges precisely on singleton inputs. After a first duplicate the second step always preserves the pair, paying one error on a singleton. After a first singleton both recent answers are correct. This attains the upper bound without a clock.

Finally, a stationary kernel with independent draws can be sampled in advance as independent copies of a deterministic writer and recent-reader table pair. If the pair $T$ has positive probability $p_T$, using it at all $L$ stages has probability $p_T^L>0$. Also fix any initial and terminal tables of positive probability. An exact optimum would therefore include an optimal stationary deterministic realization, contrary to the proof in the mixed cases above. Compactness of the product of finite simplexes and continuity of the objective imply strict separation of the maxima, including randomized stationary kernels. Mixtures selected once at initialization cannot improve their maximum either. ∎

## 4. What is being protected?

The transition does not restore a lost message. It stops risking a **still distinct** message when there are fewer expensive writes left. For binary instructions the same input may force an overwrite early and a deliberate recent mistake later. An intervention deleting a state only at the final read would miss the time when the options disappeared.

The assumptions matter. With $m=d=2,K=3,L=1,\lambda=2$, the uniform-fact formula gives $3/4$. If one fact instead occurs with probability $9/10$, duplicate it and merge on the other. Recent errors remain zero and old accuracy becomes $19/20$. If a later input directly reveals the old instruction, coupling both histories to the same future is not the evaluation distribution. If a real agent sees its complete transcript or reads a mutable file, a merger of register addresses need not destroy information. These are restrictions on the intended use of the theorem.

[Real-time communication with finite memory](https://adityam.github.io/files/projects/real-time/journal/2009-real-time.pdf) provides a general dynamic-programming context. [Multi-version coding](https://arxiv.org/abs/1506.00684) studies consistent distributed storage. [Bounded synapse models](https://www.nature.com/articles/nn1859) study the loss of old signals as new patterns arrive. Here a single register must expose both a current and a delayed readout, with the recent error price paid at every step. We have not established priority for the formula over the entire source-coding literature.

The [review record](../docs/research/overwrite/) covers the rejected threshold and the decision to withhold experiments. There is no evidence here of a win on an agent benchmark, generalization to unseen tasks, or learned discovery of memory representations.
