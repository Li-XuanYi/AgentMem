# How much credit is hidden in one retrieval result?

**Abstract.** A single success flag for a group of records may reveal which records must travel together, provided the logging policy varies how many records it shows. We give a sharp order threshold for identification at unseen budgets under conjunctive feedback. We then test how much this could explain in a conversation benchmark. Two learners improve on a text-only cross-encoder by ten percentage points or more in conversation-averaged evidence recall. A speaker rule accounts for most of the gain. Of 306 positive logs, only five require two records and none requires three. Both learned updates degrade retrieval on a second corpus. In this setting, a large improvement over the original ranker provides little evidence of learned interactions.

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

## Three read lengths have a sharp limit

For the ten-record pool, suppose that $F$ is known on **every** subset of sizes 3, 4 and 5. This is a population statement. If all feasible supports have size at most three, every other budget is identified. There are 175 coefficients. The design matrices on size 5 alone, sizes 4 and 5, and sizes 3 to 5 respectively have ranks 45, 55 and 175 when the first two matrices are restricted to the 55 terms of order at most two. The [tests](../tests/test_onebit.py) check these ranks numerically.

Here is a constructive argument. To compare two sets of size $b=1,2$ differing in a single slot, hold their common $b-1$ records fixed. Add the same $k-b$ records to both sets, chosen uniformly outside their union. Let $D(k)$ be the expected difference in success. Each uncancelled term contains one of the two competing records. The term can need at most two of the random additions. For $j$ specified additions its completion probability is $\binom{k-b}{j}/\binom{9-b}{j}$. Hence $D(k)$ has degree at most two. Interpolate $D(b)$ from the three observed lengths. For example $D(2)=3D(3)-3D(4)+D(5)$. Comparisons connect every set of size $b$ by swaps. For sizes above five apply the same argument to the complement function $F([10]\setminus S)$, also of degree at most three, with observed lengths 5, 6 and 7. For the absolute level, the average at size $k$ is a cubic with zero constant, since each size-$m$ support appears with probability $\binom{k}{m}/\binom{10}{m}$. The three lengths determine it. Knowing all values determines all masses by subtracting the contributions of strict subsets.

Allowing four necessary turns destroys this guarantee. Add or subtract the perturbation

$$
\epsilon (|S|-3)(|S|-4)(|S|-5)\sum_{i\in S}a_i,
$$

with distinct coefficients of zero sum. Multilinear reduction on binary inputs gives degree at most four. It vanishes at the empty and full sets, so it changes neither baseline nor total mass. Small perturbations about positive uniform masses at each order give two legal models. They agree on all training lengths and have opposite preferences at every other nontrivial budget. Fixed-size training is sufficient for its own decision in the population. Claims about **different** future budgets need a restriction on order. Large signed interpolation weights can make this guarantee expensive to use with finite logs.

**General form.** For a pool of $n$ records, let the observed sizes be any $d$ consecutive positive integers strictly less than $n$. The same proof identifies every nonempty-support model of order at most $d$. For any unobserved lower size, average its swap differences over common additions. An uncancelled term uses at most $d-1$ random elements, so the difference interpolates from the $d$ observations. The largest common addition fits because the final size is at most $n-1$. A complement swap deals with every larger size, even if the complement polynomial is signed. There are no interior gaps. The absolute means follow by including size zero. For order $d+1$, replace the cubic product above by the product over the observed levels. This ambiguity applies to the decisions at any remaining size between one and $n-1$ and to the coefficients even if there are no such sizes. It is a consequence of the polynomial representation of set functions. The requirement of nonnegative masses is respected by both indistinguishable models.

**Finite samples at one context.** Stack rows $X_{S,T}=[T\subseteq S]$ for the logged sizes and all nonempty supports up to the assumed order. The argument above gives full column rank when the observed consecutive levels cover this order. Let $W$ be any linear decoder mapping the population vector on logged slates to its values on the test slates, for example a weighted least-squares inverse followed by the test design matrix. Use $m_l$ independent uniform reads at each length $l$. Each exposure with observed bit $Y$ adds $\binom nl W_{a,S}Y/m_l$ to the estimate for test action $a$. The estimate is unbiased under the model. Let $R_{a,l}$ be the range of $\{0\}\cup\{\binom nl W_{a,S}:|S|=l\}$. With probability at least $1-\delta$, maximizing estimated value over $M$ test slates has regret at most

$$
\min\left(1,\sqrt{2\log(2M/\delta)\max_a\sum_l R_{a,l}^2/m_l}\right).
$$

Apply Hoeffding's inequality to each estimate, take a union bound, then charge the uniform error twice. This conservative bound can be vacuous. It illustrates why extrapolation coefficients and the allocation of samples across lengths matter. No such bound is claimed for a learned feature model with a single draw per context.

## What the threshold costs in repeated sampling

As a post hoc check we construct paired worlds, each with one repeated observable context, no speaker information and ten records. For true order $d=1,\ldots,4$ the difference is proportional to the sum of five positive and five negative unit coefficients over the read subset, multiplied by the product of the last $d-1$ factors among $(|S|-3),(|S|-4),(|S|-5)$. For each order in the multilinear expansion, use the largest absolute coefficient as a uniform background per support of that order. Add or subtract the coefficients, then normalize. This produces two valid distributions with identical difficulty up to relabeling.

We compare fixed five-record logging to an equal count of reads at each of 3, 4 and 5. We fit degree one, two and three by minimum-norm least squares weighted uniformly within each logged size. Each experiment averages 256 replicates in each world. [All curves](../experiments/onebit/results/controlled.json) include budgets one, two and six, with either matched total records or matched bits. The table gives regret at budget two in percentage points for the matched-order estimator through degree three and degree-three fitting for degree four.

| Required order bound | Fixed 5, 240k bits | Mixed, 240k bits | Mixed, same 1.2M records as fixed | Mixed, population |
|---|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 |
| 2 | 4.53 | 0 | 0 | 0 |
| 3 | 0.90 | 0.40 | 0.34 | 0 |
| 4 | 0.11 | 0.11 | 0.11 | 0.11 |

The order-four worlds have identical response probabilities on **every** logged subset. For order three, even a consistent inverse needs substantial data. The ambiguity has a different scale in each constructed family, so absolute regrets should be compared within rows. This experiment isolates information from read length under idealized assumptions. Real readers may accept alternate sources or fail despite full coverage.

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

An explicit inversion failure is useful. Multiply the expected inverse by 792. A singleton or pair contributes 210 on full coverage and zero otherwise. A triple contributes 0, −35, 8.75 or 131.25 when zero through three of its members are visible. Suppose the first three records are needed together with probability .55 and only record four is needed with probability .45. At budget three the inverse prefers record four with two of the first three (99.3125 against 72.1875). True success falls from .55 to .45. The read lengths contain enough information to avoid this error. The order-two inverse discards it.

## One-bit training on long conversations

**Protocol.** We use [LoCoMo](https://github.com/snap-research/LoCoMo), holding out each complete conversation in turn. We retain 1,527 of 1,986 questions after excluding category 5 (446), empty evidence (4) and unresolved citations (9). We use the [authors' turn recall branch](https://github.com/snap-research/LoCoMo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py). It returns the fraction of cited turns delivered. The primary measure averages the ten conversation means. A separate measure counts questions with complete coverage. We do not generate an answer. The feedback simulates an assessor using gold citations. The learner receives one binary coverage result for each training question, not the citations. Each fold uses the same log for any shared training question. A privileged comparison alone receives item-level labels.

For each question we take a pool of 50 by reciprocal rank fusion of BM25 and quantized MiniLM, then score each original turn with the [MS MARCO MiniLM-L6 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). Keep the top eight and up to two neighbors of the top two from the same session within this pool, filling remaining positions in score order. Every learned method delivers five intact records from these ten. Features include the strength of neighboring hits, whether the question names the current speaker, and text properties such as person and question marks. The cross-encoder itself only sees turn text. At the same number of records the methods can return different numbers of bytes.

Estimator A fits the centered moments above by ridge regression. Estimator B uses a softmax over 56 hypotheses. Singleton weights are normalized positive masses $q_i$ given by a softmax of half the original logit plus a linear correction. Pair weights are $q_iq_j\exp(\beta+w^\top\psi_{ij})$. A free positive weight represents failure. The likelihood for each observed bit marginalizes over the hypotheses consistent with it. All methods use fixed regularization and exhaustive selection over 252 sets. This estimates an assumed distribution, with no guarantee of identifying the shared parameters. The estimators use different inductive biases and score offsets.

| Method | Conversation mean | Question mean | All / 1,527 | Repairs / losses vs cross | Mean bytes |
|---|---:|---:|---:|---:|---:|
| Original cross-encoder | 40.61% | 40.99% | 577 | 0 / 0 | 672 |
| Prefer named speaker, break ties by candidate order | 50.98% | 51.09% | 715 | 140 / 2 | 695 |
| A, two-order inverse | 50.67% | 50.78% | 710 | 142 / 9 | 731 |
| A, single terms only | 51.25% | 51.37% | 719 | 147 / 5 | 740 |
| B, latent support | 51.55% | 51.70% | 724 | 150 / 3 | 742 |
| B, rank by marginal inclusion | 51.57% | 51.72% | 724 | 150 / 3 | 742 |
| Single-support likelihood | 51.27% | 51.41% | 719 | 147 / 5 | 754 |
| Direct regression on slate features | 50.15% | 50.26% | 707 | 137 / 7 | 737 |
| Privileged item labels | 51.65% | 51.78% | 724 | 151 / 4 | 757 |
| Best feasible subset from the ten | 52.53% | 52.66% | 737 | 160 / 0 | — |

Both primary contrasts improve in all ten folds. The differences are 10.06 and 10.94 percentage points. Paired conversation bootstrap intervals are [8.44, 11.52] and [9.43, 12.42] points. Two-sided enumeration of sign flips with Holm correction yields .00391 for both comparisons. Training folds overlap and these corpora have been explored previously. We report sensitivity measures, with no claim of independent confirmation. The [plan](../experiments/onebit/PLAN.md) and [prediction manifests](../experiments/onebit/results/before.json) preceded scoring. See [full tables](../experiments/onebit/results/primary.json) and [separate logs](../experiments/onebit/results/seeds.json).

**What carries the improvement?** B beats the speaker rule by 0.57 points (five wins, paired sign-flip $p=.160$). It selects the same sets as the marginal rule on 1,496 questions. Only 30 of 226 two-turn questions and four of 179 longer ones admit full coverage in the pool. The main log exposes 6,358 records in 1,527 reads, including 301 singleton successes, five pair successes, and no higher-order successes. Across ten independent logging seeds B beats the single-support likelihood three times. These seeds measure sensitivity on the same questions. Independent labels and a larger corpus would be required to support a claim that pair learning reliably helps.

**Transfer.** Fitting on all ten conversations and reusing the weights on [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) lowers turn Recall_all@5 in the preselected 334-question split. Relative to 263 full hits, A repairs four and loses 22. B repairs four and loses 24. On all 419 eligible questions the counts are 330, 308 and 307 for cross, A and B. Only user turns are eligible in this setting. Speaker prioritization alone leaves the original ranking unchanged. We have no evidence of improved downstream answers or task completion.

## Testing the explanation

![Retrieval and controlled regret under different logging designs](../docs/research/onebit/credit.png)

*Figure 1.* Left, adding the speaker before ranking the original 50 records changes which records survive the ten-record shortlist. The three learned models are retrained separately for each input format. Right, two-record decision regret in the controlled two-support family. Error bars show 1.96 Monte Carlo standard errors across 256 paired-world replicates. At matched exposures the mixed design receives 25% more feedback bits. The table above also matches bits.

**New budgets on the same conversations.** We froze the fitted B models from all ten logs and changed the output length to one or two. Neither training scheme had sampled these sizes. Relative to the fixed-five fit, varying length improves conversation-averaged recall by 0.20 and 0.17 percentage points on average, with positive changes in seven and eight logs respectively. The first log has 563 and 658 complete hits, against 561 and 653. See [budget curves](../experiments/onebit/results/lengths.json). When explicit name-match features are removed from training and inference at five, B drops from 51.55% to 48.97%. Keeping the original score offset and learning only a name-match coefficient with the singleton model gives 50.05%. Equalizing the original cross-encoder's per-question return bytes while reoptimizing over five-record sets gives 683 complete hits for B and 688 for the speaker rule. These [tests](../experiments/onebit/results/bytes.json) isolate several potential sources of improvement. They cannot validate the population theorem directly.

**The stronger text baseline.** We ran the same cross-encoder on all 76,350 question–turn pairs with the public speaker name prepended to the turn. Keeping the original ten and changing only the last ranking gives 720 complete hits. Ranking all 50 with the added prefix gives **818**, beyond the 737-hit ceiling of the old shortlist. Even preferring the matching speaker across 50 and breaking ties by original rank gives 800. See the [input audit](../experiments/onebit/results/named.json).

We then [retrained](../experiments/onebit/results/rebase.json) each learner under the new shortlist using the same random positions, separate feedback bits and identical features apart from changes induced by the reranking. No logs were combined. The following comparisons were added after seeing the primary results. The byte limit, when applied, is the raw UTF-8 length returned by the speaker-prefixed ranker on that question. The reader receives raw records in every arm.

| Method | Recall at five | Complete | Gained / lost | Recall with byte cap | Complete with cap |
|---|---:|---:|---:|---:|---:|
| Speaker-prefixed cross-encoder | 59.19% | 818 | 0 / 0 | 59.19% | 818 |
| A | 59.98% | 827 | 29 / 20 | 59.08% | 813 |
| B | 59.78% | 827 | 20 / 11 | 59.34% | 820 |
| Real-position centering (flat) | 60.41% | 835 | 32 / 15 | 59.99% | 829 |
| Single-support likelihood | 60.15% | 831 | 22 / 9 | 59.53% | 822 |

The differences against this stronger comparator are 0.78 and 0.58 points, with exploratory Holm-adjusted sign-flip values of .125 for both. When constrained by return bytes, B gains 12 complete hits but loses 10. The single-support fit improves macro recall in all ten log draws with a mean increase of 0.58 points under that cap. No log gives either main learner a two-point increase over the speaker-prefixed comparator. This changes the interpretation of the first result. Changing what is visible before shortlisting matters more here than estimating which evidence must appear jointly.

## Scope

Learning from a binary reward for a slate is studied in [logistic contextual slate bandits](https://arxiv.org/abs/2506.13163). [Memory-R1](https://arxiv.org/abs/2508.19828) learns memory operations from downstream supervision. [CueMem](https://arxiv.org/abs/2609.12354) links cues to source turns and expands their context. Our question concerns interventions on read length under much narrower feedback. The single-bit protocol does not limit upstream history storage or encoder access. Its order bound concerns the population response surface. A correct prediction at five alone cannot demonstrate recovery of the unknown lower-budget policy. We have no evidence that varying read length by itself improves long-running agents on unseen tasks.
