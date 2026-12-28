# How many rejected memories buy exact hindsight?

**Research note.** A writer sees an observation once. Much later a question exposes a mistake. Simply removing a retained observation from today's store can give a different verdict than replaying the entire stream without it. We study how much extra information buys the second comparison. Even with exact reconstruction, a learned correction to the writer performed worse on held-out dialogues.

## 1. What can be reconstructed

Let each record carry an independent payload, an immutable cost and a priority with a fixed total tie order. A stream arrives in batches. After each batch the writer keeps a subset of the previous archive and the arrivals. We fix future observations even when an earlier one is removed. Our target is the exact set of final records, including their contents, for a deterministic read and reward supplied later. The counterfactual changes what the writer saw. It does not simulate a different environment response. The credit of x is the observed reward minus the reward if x had never arrived.

There are L increasing size ceilings $t_1,\ldots,t_L$. A record belongs to the smallest tier that fits it. Larger records are always ineligible. Layout $m$ provides $m_j$ slots of size $t_j$. In priority order assign each record the smallest free compatible slot or reject it. Smaller records can use larger slots. Write $B_m(P)$ for the winners in pool P. This is classical greedy choice on a nested transversal matroid. Equivalently every suffix of tiers has at most as many selected records as slots. Matching the largest records first proves sufficiency of these inequalities. Greedy best fit preserves feasibility by an exchange of assigned slots.

We allow an alternate layout $m'$ on the same ceilings and up to d arbitrary removed observations. A summary must answer each request independently, with no retrieval from the old history. For half-open intervals use $m[a,h)=\sum_{i=a}^{h-1}m_i$, allowing $h=L+1$.

**Theorem 1 (exact rejection depth).** Retain the winners plus the first $b_j$ rejects by priority in each tier. The smallest fixed per-tier depths sufficient for every stream are

$$
 b_j=\max\left(\{0\}\cup
 \left\{d+\min\big(m'[j,h),\,m'[a,h)-m[a,h)\big)
 \ \middle|\ a\le j<h,\ m'[j,h)>0\right\}\right).
$$

For a menu of requests take the coordinatewise maximum. This is tight for a prefix of rejects per tier. The hard streams for different coordinates need not coincide. Recompute greedy choice on the summary after deleting the requested IDs and setting the new layout. The same summary can be updated online.

*Proof.* For a priority prefix P, let $N_i$ count records of tier at least i and let $M_i=m[i,L+1)$. Include the zero empty suffix. The number of unmatched records in a maximum matching is $\max_i(N_i-M_i)$. Each suffix gives a lower bound. Removing that many largest records satisfies all suffix constraints. Thus a new tier-j record is rejected exactly when

$$
 G_j=\max_{a\le j}(N_a-M_a)-\max_{h>j}(N_h-M_h)\ge 0
$$

just before insertion. Only the left side increases for a tier-j arrival. An arrival above j increases the left maximum by one and the right by at most one. A smaller arrival cannot decrease the gap. Hence through the r-th tier-j rejection $G_j\ge r$.

Consider such a rejected item that is now accepted. Compare prefixes **through** that item. Pick an old maximizing left endpoint a and a new maximizing right endpoint h. The new left maximum after acceptance is at most the new right maximum. Thus $N'[a,h)\le m'[a,h)$, with primes denoting the intervened prefix. Also $m'[j,h)>0$ because the accepted item belongs to that interval. The old gap satisfies

$$
 r\le G_j\le N[a,h)-m[a,h)\le m'[a,h)-m[a,h)+d.
$$

There are at most $m'[j,h)+d$ old tier-j items in that prefix by the same argument with left endpoint j. Combining gives the bound. Every alternative winner is therefore present. Skipping nonwinners cannot change a deterministic greedy scan.

For tightness fix a maximizing interval with positive bound. First saturate all slots at h or above in both layouts using enough tier-h records, omitting this step for the empty suffix. Then present $p=m'[a,j)$ tier-a items, d tier-j items to be deleted, and $q=m'[j,h)$ further tier-j items. After the deletion all these surviving lower records fit the new layout. In the old scan, put $u=m[a,h)$. The fillers take $\min(p,u)$ slots. The last two blocks therefore have at least $d+q-\max(0,u-p)=d+\min(q,p+q-u)$ rejections. The last item attains the bound since a rejection within a tier prevents any later admission in that tier. This covers $a=j$ with zero fillers.

For the online claim, adding more predecessors cannot decrease the rejection gap. Rejected records stay rejected under arrivals, including arrivals with higher priority. Greedy on the old winners and new batch therefore recovers the new winners. Any discarded reject still has at least $b_j$ better rejects of its own tier. It cannot be needed in the new summary. This proves induction at every boundary. The proof requires immutable ranks and ceilings. $\square$

For a single deletion at fixed positive quotas the bound is one per tier. Without deletion, any simultaneous changes adding at most one slot on **every contiguous interval** also cost at most one per tier. Combining both requests may require two. With old quotas (1,1), new quotas (0,2), and three large records, deleting the highest priority one promotes both large rejects.

**Payload lower bound.** With all quotas positive and a fixed layout, exact answers to all deletions of up to d records can require $d\sum_j t_j$ extra payload units above the winners. Supply $m_j+d$ records at each ceiling and prioritize larger tiers first. For any tier, deleting d of its first records exposes the last d positions as needed across the requests, since higher slots stay full. All payloads are recoverable from the summary and its answers. Independent arbitrary strings at known positions give the information bound even for lossless encodings of bounded worst-case length. This idealized statement treats sizes as payload capacity and priority as public. Headers with predictable bits reduce independent payload. Implementation accounting includes all serialized bytes. The bound concerns exact record recovery, not a prescribed scalar reward or typical natural language.

## 1.1. An adaptive summary for arbitrary menus

This extension addresses the distinction between a fixed depth and the payload actually needed by a particular history.

**Theorem 2 (minimal payload with public keys).** Let a finite menu contain pairs $(m',d)$ authorizing a layout and any deletion set of size at most d. Include the original layout at depth zero. Keys, lengths, priorities and the menu are public and payloads are independent arbitrary strings. At a particular record of tier j let N count its strict priority predecessors by tier, using interval notation for sums. Retain exactly the records for which some menu entry and $h>j$ satisfy

$$
 m'[j,h)>0,\qquad
 \max_{a\le j}\{N[a,h)-m'[a,h)\}<d.
$$

This is the union of all requested outputs. Its total payload size is optimal for this key sequence in the worst case over payloads, even for arbitrary encodings. No counterfactual ID-to-archive map is required.

*Proof.* A retained item must be a winner for at least one allowed request. By the gap test before arrival this requires a right endpoint h where all left overloads after deletion are strictly smaller. This implies the displayed conditions, since each interval can lose at most d records. Conversely delete up to d predecessors of the largest tiers **below h**. This simultaneously removes $\min(d,N[a,h))$ from every relevant interval. The positive room condition handles intervals with fewer than d records. All left overloads become strictly smaller than the overload at h. The record is admitted.

Necessity follows by querying all outputs. Together they recover all independent payloads in the union. Sufficiency follows by scanning just this union. The lower bound concerns payload alone. A scan after sorting takes $O(nL|\mathcal M|)$ time for n records and menu $\mathcal M$, using prefix counts. $\square$

**Online closure lemma.** Let U denote the menu union, P the past and T a new batch. Then $U(U(P)\cup T)=U(P\cup T)$. For any allowed deletion set, its restriction to P was allowed too. Every item outside U(P) was either deleted or rejected under this restriction. Gap monotonicity preserves rejection when higher-priority items arrive, even if the stream is in reverse priority order. Dropping these items preserves all winners. Conversely, each deletion request on the reduced pool is also valid on the full pool by deleting the same IDs. Thus both pools give the same family of outputs. This works without a public key log in the implementation, where every retained record pays for its own key.

**No additional payload for some layout changes.** Assume every original quota is positive. Suppose the menu already allows up to D deletions at the original layout. Any new request satisfying

$$d+m'[a,h)-m[a,h)\le D\qquad\text{for every interval}$$

adds no new records to the union. Indeed the same h witnessing the new predicate works at the original layout with D deletions. Positivity matters. With original quotas (1,0), no number of deletions recovers a large record, but the layout (0,1) can admit one.

**Worst case over public keys.** At any tier j, at most $\max_{(m',d)}(m'[j,L+1)+d)$ items of that tier can be in the union. This follows from the predicate with $a=j$. An exact finite dynamic program starts with zero counts, appends any tier satisfying the predicate, earns its ceiling in payload if the base layout rejects it, and maximizes the sum over paths. Counts alone determine the predicate. A stream attaining the optimum needs no items outside its union since removing those preserves every requested output on the remaining stream. Each path is realizable with independent strings filled to the ceilings. This yields an exact worst-case extra payload, with state count potentially exponential in the number of tiers. For ceilings (1,2), original quotas (1,1) and alternative (2,1) with no deletions, the fixed depth rule allows three extra units. The true maximum is two. Here the alternative is a mathematical request with a larger budget, outside the equal-budget experiment.

More explicitly, let $P_j(c)$ denote the menu predicate at prefix counts c and $A_j(c)$ the base predicate at depth zero. With the maximum of an empty set defined as zero, the continuation value is

$$
V(c)=\max_{j:P_j(c)}\left\{t_j(1-A_j(c))+V(c+e_j)\right\}.
$$

The online lemma with empty future batch justifies discarding all records outside the union, preserving both base and menu outputs. If $K_j$ is the count bound above, transitions strictly increase total count up to $\sum_j K_j$. At most $S=\prod_j(1+K_j)$ states are visited. A straightforward memoized implementation takes $O(SL^2|\mathcal M|)$ time and $O(SL)$ words for states keyed by count tuples. The program is for small theoretical instances only.

**Limits.** If a discarded record's priority can rise above a winner, even a single slot need not be recoverable without a log. All reconstruction results use fixed priority and record size. The slate calculation below additionally assumes that removing one record cannot change the scores of the others.

## 2. Same winners, different cost of hindsight

**Proposition 3.** Greedy byte packing that skips nonfitting records can require quadratic extra payload for single deletions. Nested slots can have the same visible winners on the same stream with linear extra payload.

Use a single batch of capacity $2t$ in integer payload units. Present one record of size t. For $i=1,\ldots,t$, present a unit record $x_i$ followed by $y_i$ of size $t-i+1$. Use presentation order as priority. Byte packing accepts the first record and all x. Each y misses by exactly one. Omitting $x_i$ admits $y_i$, so a summary answering every omission must encode all y payloads, totaling $t(t+1)/2$. With t unit slots and one large slot the original winners are identical. Theorem 1 needs only $1+t$ extra units. Ordinary packing with indivisible unit-minimum records also has a quadratic upper bound for a **single batch**, by storing the outputs for each winner deletion. This upper bound argument need not hold over many batches. The separation changes the choice rule. The two writers answer different counterfactuals. It gives no distributional gain guarantee.

## 3. A repeated replacement can masquerade as many lessons

At fixed layout deleting a winner x replaces it with at most one reject $y_x$ by matroid exchange. Deleting a loser leaves the same archive. For a question q let $F_q$ depend only on an ordered top-k slate under fixed record scores. Write $B-x$ for removal and treat a missing replacement as a no-op. The effect of refilling the vacancy splits into

$$
 F_q(B-x+y_x)-F_q(B-x)=
 \underbrace{F_q(B+y_x)-F_q(B)}_{\text{shared by every winner with this replacement}}+I_{q,x}.
$$

**Observation 4.** For each q at most k winners can have $I_{q,x}\ne0$. Removing a winner outside the original top k changes neither the original slate nor the slate after adding any one replacement. This also bounds the number of affected winners by ten for a fixed top-ten shortlist followed by deterministic reranking. The auxiliary $B+y$ is a scoring calculation on records already in memory. It need not fit the visible slots. This is a post hoc diagnostic. It does not identify causal effects across policies.

## 4. Experiments

We use the [LoCoMo dialogues and retrieval protocol](https://github.com/snap-research/LoCoMo) with the [author benchmark](https://arxiv.org/abs/2402.17753). Our streaming storage constraint, controls and all-evidence outcome are study-specific. Each of ten conversations is held out in turn. Speakers prefix the text. A frozen all-MiniLM-L6-v2 cosine reader ranks only survivors. We require every cited turn in the first five and separately compute the author's evidence recall. There are 1,527 eligible questions. No question, score table or label enters the held-out writer. The data have been used in earlier exploration.

The 16 KiB limit includes a 1,024-byte control area, raw UTF-8 records with six-byte frames and all reserves. Ceilings are 64, 96, 128, 160, 224, 320 and 480 bytes with 18, 25, 20, 14, 9, 5 and 4 visible slots. Every tier reserves one extra record. Average final usage was 14,122.9 bytes, comprising 11,898.2 visible bytes, 1,200.7 reserve bytes and the control area. Visible slots stranded 1,989.8 bytes on average. Within-session workspace and a shared frozen encoder are excluded. All observations fit the largest ceiling in this cohort.

**Reconstruction.** Small exhaustive checks cover 248,832 intervened scans and 1,166,400 prefix updates. A constructive test reaches the bound in 4,450 positive coordinate cases. At all 272 real boundaries we compared the summary with a full-history suffix-constraint scan. All 84,743 single deletions and 18,224 alternate layouts matched, including 12,512 layouts changing more than two tier counts, counted across boundaries. Simple erasure missed the winning set in 21,228 cases. Keeping a whole second greedy basis also worked, but exceeded 16 KiB at 222 boundaries. Two reserves per tier with the original visible quotas happened to fit all these traces though the worst-case space exceeds the limit. No real-world quadratic overhead appeared. The ten final nested stores together needed 9,719 bytes of distinct replacements, compared with 9,863 for raw-priority byte packing and 7,488 for density packing. These are payload unions under different choices, excluding maps, computed after replay.

**Credit.** Removing one of 950 final winners from history instead of from the final store changed the vector of per-question outcomes in 156 cases. The sign of total credit changed in 125, including 106 apparently neutral decisions. No strictly positive credit turned strictly negative or vice versa. There were 158 changed question–deletion pairs covering just 17 questions. Of those pairs 155 matched the shared term exactly. Across all pairs the interaction was nonzero 11 times, including cancellations. Dropping it gave the right total credit sign for 946 of 950 records. These are repeated contrasts on ten clusters. With ordinary raw-priority byte packing, removing 17 observations which no longer survived nevertheless changed the final store. In 13 cases the outcomes changed too.

**Learning.** Train a 28-feature linear count predictor on nine previous dialogues. For each of those dialogues log a store using only the other eight to fit its writer. Let $z=f(x)-f(y_x)$ with missing features zero, $c$ the signed change in number of fully covered questions, and $w$ the logging weights. Fit a shared residual v minimizing $\sum(c-z^\top w-z^\top v)^2+8\|v\|^2$. Add it once to the nine-dialogue head. The two policies store the same number of records. Their decisions differ. The initial supervised fit uses historical data, while generating the replacement contrast uses the serialized archive and delayed evaluator. It does not require a log of every evicted payload.

| Writer at 16 KiB | Complete questions | Mean complete % | Mean recall@5 % |
|---|---:|---:|---:|
| FIFO | 146 | 9.95 | 10.77 |
| Count per byte | 338 | 22.53 | 26.36 |
| Count without length normalization | 343 | 22.72 | 26.78 |
| Capacity-conditioned marginal per byte | 350 | 23.28 | 27.65 |
| Separate bins | 246 | 16.55 | 19.29 |
| Nested slots without reserve, more visible slots | 259 | 17.35 | 20.27 |
| Nested slots with reserve, initial head | 249 | 16.73 | 19.51 |
| Residual from erasure | 247 | 16.21 | 19.24 |
| Residual with shuffled replacements | 199 | 13.09 | 15.90 |
| Residual with actual replacements | 211 | 14.04 | 16.47 |

The prespecified comparison lost 2.69 percentage points (three wins, seven losses, paired conversation bootstrap interval −5.77 to −0.38 points, exact two-sided sign flip p = 0.0508). Overlapping training folds and multiple prior studies limit inference. The residual also lost at 8 and 32 KiB. It lost with plain byte packing too. A shuffled replacement gives a synthetic label and need not be feasible. This comparison measures reliance on the pairing. No second reader was triggered. We do not claim a retrieval improvement or an end-to-end agent result.

**Post hoc checks.** The adaptive union matched explicit enumeration in 7,270 small prefix checks and the dynamic program matched all 48 small worst-case comparisons. On real streams the adaptive archive was strictly smaller at 167 of 272 boundaries. It saved 54,921 of 257,650 accumulated reserve bytes across snapshots, which reuse records. At the ten final boundaries it saved 2,288 of 12,007 reserve bytes. All tested alternate layouts required zero further payload. The read set is unchanged. On the 90 training logs, 1,868 of 1,915 changed question–deletion pairs matched the shared term. Ignoring interactions got 46 of 8,550 credit signs wrong. Training contexts recur across folds. These are counts of decisions, not independent examples.

![Frequency of changes per question and shifts in complete retrieval by held-out dialogue](../docs/research/reserve/refill.png)

## 5. Relation to earlier results

| Specific result | What is already available | What our calculation additionally asks |
|---|---|---|
| [Yokoi, Theorem 3.10 in the working paper](https://www.opt.mist.i.u-tokyo.ac.jp/~yokoi/paper/Yokoi2015_revised.pdf) | Characterize choices by coherent rejections on circuits of a fixed matroid | How far down one size class must rejections be retained when quotas may change? |
| [Tropical Kirchhoff formula, Theorems 1 and 2](https://web.vu.lt/mif/s.jukna/ftp/Kirchhoff.pdf) | Optimal base weight under deletion or contraction and a single weight perturbation | Which exact payloads can enter under simultaneous quota changes and bounded removals? |
| [Dütting et al., ICML 2022](https://proceedings.mlr.press/v162/duetting22a.html) | Constant-factor guarantees for monotone submodular value after adversarial deletions | What is the exact output union for one fixed order, with a specified nested menu? |

The predicates exploit the chain of constraints. They do not handle general submodular optimization. Classical choice and postoptimality identities may furnish other derivations of the special cases.

[Matroidal choice](https://epubs.siam.org/doi/10.1137/17M1138121) supplies the substitutes property. [Matroid postoptimality](https://www.sciencedirect.com/science/article/pii/S0166218X2030439X) studies replacement sensitivity. [Deletion-robust submodular maximization](https://proceedings.mlr.press/v162/duetting22a.html) targets value after deletion under matroid constraints. Our narrower target is the identity and contents of the deterministic greedy winners under a specified menu of quota changes and deletions. The candidate contribution is the exact per-tier depth with an online update and the matched-winner separation. We have not established priority over all sensitivity or streaming results. [MemCredit](https://arxiv.org/abs/2611.15600) and [retained-state credit](https://arxiv.org/abs/2612.34425) motivate measuring downstream utility. Here a known evaluator can be rerun. A single scalar reward would generally be insufficient.

[Plan](../experiments/reserve/PLAN.md) · [Implementation and replication](../experiments/reserve/) · [Numeric outcomes](../experiments/reserve/results/) · [Chinese report](../docs/research/reserve/)
