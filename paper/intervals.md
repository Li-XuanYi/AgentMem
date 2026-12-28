# When adding memory loses evidence

**Abstract.** A writer that improves final answerability can still fail to protect previously accessible evidence. We study a streaming, fixed-storage writer with a later top-five reader. For each question, the probability of complete coverage under uniform thinning has a single peak. We exploit the two endpoints of a successful read to train per-record priorities and study joint edits at a memory boundary. On ten held-out LoCoMo conversations, the first writer raises complete hits from 338 to 350 at 16 KiB, below our preregistered effect threshold. Among 506 questions for which both writers had already delivered complete evidence at the same earlier boundary, each finishes with 322 successes. A proposed swap model misses every strict joint repair in its live histories. These results distinguish acquiring additional coverage from preserving it.

## A decision that outlives both records

In one LoCoMo replay, an exchange at session 20 raises the number of fully covered questions from 36 to 39. It replaces record 427 with record 434. Both branches continue with the same learned policy on identical future sessions. By session 23 neither record remains in either archive. At session 28 both have exactly the same vector of complete-coverage outcomes across the old questions. Their stored records still differ.

At the last session a previously unseen turn, 668, becomes the only cited evidence for question 174. Both writers store it. Without the exchange it ranks fifth. After the exchange two other retained turns, 376 and 299, also outrank it. Its rank falls to seven. Neither the query nor the new evidence was available to the writer at the time of the exchange. The final counts are 37 without the edit and 36 with it. This [selected case](../experiments/intervals/results/witness.json) uses one-based session numbers and zero-based eligible question and turn indices within conversation index four. The selection was retrospective and the initial intervention used true labels. At session 28 the common bit vector is a diagnostic over the eventual questions. It is not the full state of the writer.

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

## An irreversible writer

**Data and timing.** [LoCoMo](https://github.com/snap-research/LoCoMo) contains ten conversations. We follow our historical filter of 1,527 of 1,986 questions, excluding category 5 (446), missing evidence (4) and unresolved references (9). We leave each conversation out of training in turn. The writer consumes one complete session at a time and cannot inspect future questions. A checkpoint consists of selected turns and a 1,024-byte header for the learned parameters and control state. Records carry the original text, a speaker prefix and six bytes of metadata. We decode from this representation at the next boundary. A dropped record never returns. This is persistent state accounting. Incoming session buffers, temporary computation and the shared frozen readers are excluded. Twenty-one questions require more than five records and count as failures.

**Credit.** We train compact linear heads using only past conversations with full citation labels. The baseline predicts each turn's citation count from 28 text and position features by ridge regression. In each live pool it admits the highest predictions per stored byte first, skipping records that do not fit. Writer A changes the regression target to the sum of signed size-conditioned marginal contributions over old questions. On a training conversation the reference size is the usable capacity divided by its mean record cost, rounded down and capped at $n-1$. This approximates a byte budget with a count. No estimate uses the average length of a held conversation. We compare with a uniform average over sizes, a 32-draw estimate per class, positive credit only, full-archive deletion, a binary citation target and simple eviction policies.

**Exchange.** Writer C begins with the citation-count policy. At each old session boundary we form all feasible one-for-one exchanges between provisional rejects and admissions. Train on these events using a citation-count model fitted on the other eight old conversations. For each pair the label is a change in complete hits at this boundary, including the possibility that a question needs later evidence. We separately regress addition, deletion and residual terms on incoming, outgoing and pair features. Pair features include speaker, proximity, lexical overlap and text properties. C executes at most one positive predicted exchange. Its updates persist. Controls regress the whole change jointly on the same columns, omit or shuffle the interaction, or permit four disjoint positive proposals. These are local teachers. The training prefixes follow the citation-count policy, so later deployment prefixes can differ.

**Readout.** The main reader uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) cosine similarity over only the speaker-prefixed survivors. The stronger reader reranks the ten highest surviving scores with [MS MARCO MiniLM-L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). We memoize independent neural calls. No retrieved candidate can come from another store. The primary metric requires all cited turns in the five returned records, averaged first within conversations and then across conversations. We also run the authors' [per-question turn recall](https://github.com/snap-research/LoCoMo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py) branch. There is no generator. The [plan](../experiments/intervals/PLAN.md) and [archive and prediction manifests](../experiments/intervals/results/manifest.json) preceded final scoring. The data have been used repeatedly in earlier work.

## Extra coverage without a retention gain

![Ever covered versus lost questions and final changes after shared success](../docs/research/intervals/checkpoints.png)

*Figure 1.* The stacked bars count questions for which each policy returned all references at least once. On the right, each row requires earlier simultaneous success at least the indicated number of sessions before the end. Gains and losses compare the final coverage bits. The cohorts are nested.

| Writer at 16 KiB | Complete / 1,527 | Macro complete | Macro turn recall | Reranked complete |
|---|---:|---:|---:|---:|
| Latest first | 146 | 9.95% | 10.77% | 169 |
| Citation count | 338 | 22.53% | 26.36% | 380 |
| Cited at least once | 346 | 22.97% | 26.68% | 387 |
| A, signed endpoints | 350 | 23.28% | 27.65% | 387 |
| Positive terms only | 348 | 23.05% | 26.79% | 379 |
| Uniform over sizes | 348 | 23.07% | 27.42% | 385 |
| C, one exchange | 335 | 22.26% | 26.12% | 380 |
| Direct net exchange | 334 | 22.28% | 26.08% | 380 |
| All records, unlimited | 500 | 32.61% | 36.50% | 598 |

For A versus citation count the [primary difference](../experiments/intervals/results/dense16384.json) is +0.75 percentage points, paired conversation bootstrap interval [−0.26, 1.58], two-sided sign-flip $p=.352$ after Holm correction. C changes it by −0.26 points [−0.91, 0.20], adjusted $p=.50$. Both miss the two-point and significance criteria. Folds share training histories. Intervals and tests indicate sensitivity to the ten conversations. The [second reader](../experiments/intervals/results/second.json) gives A seven additional hits, tied with the simpler binary target. With 96 records A achieves 402 hits to uniform weighting's 405. At 32 KiB the count predictor without cost normalization reaches 484 versus 463 for A. There is no robust advantage over strong controls.

**Where the twelve hits come from.** A repairs 48 questions and breaks 36. Among transitions between missing evidence and a complete read there are 39 repairs and 34 losses. Among questions with all evidence stored under both policies there are nine repairs and two losses. A changes 53 stored but unreadable cases to missing and 26 in the opposite direction. The count with every reference stored among questions requiring at most five falls from 570 to 548. In the reranked comparison the net changes in the two repair channels are zero and seven. [Transition tables](../experiments/intervals/results/flow.json) distinguish these paths.

**When a question first becomes accessible.** In a post hoc replay we apply the eventual question retrospectively to every checkpoint. We never feed those answers to the writer. This measures availability of annotated records even when the question was not meaningful yet. The baseline is complete at least once on 530 questions and loses 192 by the end. A reaches 585 and loses 235. Of A's 958 questions with missing evidence, 476 first lose a necessary turn on admission, 481 first lose an earlier survivor, and one loses both kinds at the same boundary.

To avoid selecting on the final result, restrict to questions with simultaneous success under both policies at an earlier boundary. For 506 such questions each policy ends with 322 hits. A rescues 25 and loses 25. Coverage stays uninterrupted from the first joint success to the end in 314 baseline cases and 313 for A. Requiring at least eight more sessions leaves 408 cases, with 234 and 230 final hits. The [lifetime analysis](../experiments/intervals/results/lifetime.json) is a descriptive paired comparison conditional on both policies. No population causal effect is claimed.

**Why the exchange failed.** On C's own 222 boundaries with feasible exchanges, 321,681 legal pairs give only 25 strict joint repair events on nine question-boundaries. C captures none. Its executed changes versus the provisional archive repair 34 and break 46 question-boundaries locally. Allowing multiple exchanges yields 205 multi-edit boundaries. At twelve, the sum of single-edit changes differs from the joint change. Local totals do not equal final task gains. An intentionally generous diagnostic gives the citation baseline a last chance to exchange a retained turn for any discarded historical one. Twenty-one final questions lack one required record and have one extra blocker. Only seven admit that joint repair within the byte budget. [Opportunity audit](../experiments/intervals/results/opportunities.json).

## If local credit were perfect

In a follow-up diagnostic we fork the **same** 222 provisional archives on C's trajectory. We either skip, execute C's learned swap, maximize true single-edit gains added together, or maximize true joint gain. Every option obeys the byte constraint. The last two use retrospective labels from the held conversation. A tie prefers skipping and then the earliest legal pair by original index. Only one decision changes. Future inputs and C's policy are fixed, so subsequent decisions may differ. We replay each branch through the final session. The unit below is a question at a particular intervention boundary. Overlapping branches cannot be added to estimate the performance of a policy intervening everywhere.

| Initial decision | Local repairs / damage | Final repairs / damage | Same repaired question still ahead at end |
|---|---:|---:|---:|
| C | 34 / 46 | 125 / 167 | 12 |
| True sum of individual changes | 351 / 13 | 206 / 128 | 49 |
| True joint change | 360 / 12 | 211 / 131 | 51 |

The summed immediate optima are 348 for exact exchanges versus 338 for the fixed first-order tie rule. At **all 222 boundaries**, at least one best first-order action is also optimal under true joint credit. Arbitrary first-order ties span totals from 301 to 348. This is an existence result with access to labels. It neither supplies a label-free tie breaker nor proves that first-order credit suffices in other tasks.

Of 210 strictly improving local interventions, 80 increase the final count, 94 tie and 36 decrease it. The other twelve take no action. Only 51 of the 360 immediate question repairs remain a strict advantage on that same question at the end. This comparison counts convergence of both branches as no remaining advantage, not necessarily forgetting. In eight of the 36 reversals both initial records have disappeared from their respective branches. In 32, the initially evicted record is not among the citations of any finally damaged question. [All matched continuations](../experiments/intervals/results/replay.json) and [all 36 reversals](../experiments/intervals/results/reversals.json) give a concrete failure mode for assigning long-term credit only to records cited by the final failed read.

## Relation to learned memory policies

[MemRetain](https://arxiv.org/abs/2612.30181) replays historical questions and distinguishes never-acquired from silently forgotten answers. [Memory-R2](https://arxiv.org/abs/2605.21768) compares memory operations from common states through local rerollouts. [Retained-state credit assignment](https://arxiv.org/abs/2612.34425) estimates changes in answerability under updated states. Here the intervention is an exact edit of a bounded record store for a fixed ranked reader. The joint-opportunity count diagnoses whether an interaction learner has plausible leverage in the first place. The two writers require historical labels and a simplified criterion. We cannot infer that they learn robust long-horizon policies in open-ended environments.
