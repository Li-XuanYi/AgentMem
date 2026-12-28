# Comparing memory policies when the logged board is missing

*Working note on two frozen controllers and public PPO-GRU demonstrations*

## Abstract

A different memory policy generally changes which evidence an agent observes next. We examine two cases in a [public POPGym demonstration archive](https://huggingface.co/datasets/avanturist/popgym-datasets-48-tasks/tree/ac02ef4f11cf3797689aeb760da271ea94f3df71). In CountRecallEasy actions leave future inputs unchanged. Direct replay of a seven-bit counting policy yields a mean return advantage of 0.09451 over the recorded teacher on 3,000 streams. In ConcentrationHard a new policy exposes different cards, and the original hidden board is unavailable. We derive a lower bound from the logged positions alone. The 24-bit policy has a mean return advantage of at least 0.23962 over the recorded teacher for **every** choice of compatible boards. A conditional reconstruction separately estimates completion. The controllers exploit known task structure. Neither comparison matches training cost.

## 1. What is fixed

The [protocol](../experiments/teachers/PLAN.md) fixes the two policies in an earlier repository snapshot. It follows inspection of the paper, collection code, trajectory dimensions and two leading entries for one file per task. We use all 3,000 files of each task. The [collection script](https://github.com/CognitiveAISystems/RATE/blob/10afd9048e34abcff5899730f9e7d0a80ca7bdf2/src/additional/gen_popgym_data/gen_popgym_data.py) uses a PPO-GRU checkpoint with exploration disabled. We check the released actions against the released observations, rewards and termination indicators. We cannot verify the weights that produced them. The original policy checkpoints were inaccessible.

[ELMUR Table 5](https://arxiv.org/pdf/2510.07151#page=21) gives teacher scores 0.22 and −0.87. The archived demonstration means are 0.203359 and −0.863821. We do not assume that demonstration files coincide with evaluation seeds. We compare against the archived outcomes, never a rounded number from the paper. The collection repository specifies POPGym 1.0.6. Replaying the logs in 1.0.7 matches the measured observations and rewards. This checks the recorded paths only.

## 2. Identified replay

For CountRecallEasy, each observation gives the next value and a query. The response does not affect either deck. Each missing final card is determined by balance and serves only to check the terminal observation. Our [exact feedback controller](feedback-counting.md) receives its own correctness feedback, never the teacher's rewards. The evaluator knows the decks. The deployed controller sees only the current pair and its address. All input streams are distinct. We ran all 13 policies in the original simulator for 1,989,000 decisions and separately recomputed the teacher answers by prefix counts.

| Policy | Mean return | All 51 answers correct |
|---|---:|---:|
| Logged teacher | 0.203359 | 0 |
| Policy graph improvement, 7 bits | 0.278405 | 31 |
| Address exchange, 7 bits | 0.282288 | 41 |
| Constructive policy M3, 7 bits | 0.297869 | 11 |
| Constructive policy M3, 8 bits | 0.868092 | 1,606 |
| Constructive policy M3, 9 bits | 0.999922 | 2,998 |

The [prespecified seven-bit contrast](../experiments/teachers/results/count.json) has paired 95% bootstrap interval [0.08515, 0.10396] from 10,000 resamples of whole streams. Of the 3,000 returns, 1,851 improved, 148 tied and 1,001 fell. Policy graph improvement also beats the teacher. The incremental advantage of M3 over policy graph improvement is 0.01946. Against exchange the advantage is 0.01558, with two newly perfect runs and 32 newly imperfect runs. Forcing every transition down the success branch changes the seven-bit mean to −0.047033 without moving the first error in any episode. At eight bits all three structured controllers tie in mean return. At nine bits exchange slightly exceeds M3 on this sample.

The teacher inference call does not explicitly supply previous rewards. A [post-hoc sensitivity](../experiments/teachers/results/nofeedback.json) uses a different frozen eight-bit policy that updates before receiving feedback. Its mean return is 0.82353 and 1,539 episodes are perfect. It does not establish an information-matched comparison for the seven-bit construction. The address budgets exclude read-only tables and transient variables.

## 3. A bound without the missing cards

A ConcentrationHard board has 52 positions and four copies of each of 13 ranks. A turn flips two cards. A distinct matching pair is removed from further play and stays visible. An unsuccessful pair remains visible only in the immediate response. The horizon is 104 actions. The teacher may waste actions on permanent cards. We replay those actions exactly, including the resulting penalties. Our proof concerns [F1](../experiments/frontier/policy.py), a policy that never repeats an index within a turn and never selects a permanent card. A success yields four units and a miss costs two, in units of 1/104.

### 3.1 The local guarantee

**Lemma.** On the initial left-to-right traversal, two positions of the same rank separated by at most seven index increments cannot both survive uncollected. This is a post-hoc strengthening of the initial calculation with distance six and indices zero through fifty.

*Proof.* During the first traversal the controller keeps an ordered suffix of distinct unresolved ranks. Treat an immediate replay after a miss as part of the same block. At each block boundary, every unresolved card among the last seven **physical positions processed** remains represented. This is weaker than retaining the last seven unresolved cards, since a deletion need not recover old entries.

For $d$ ranks still active, the [first-response code](../docs/research/frontier/CODE.md) retains at least $\min(7,d)$ ordinary entries and at least $\min(6,d-1)$ when a match is pending. Between the two flips it omits the rank of the first card. All possible remaining words fit. Across the 13 alphabet sizes the largest required count is 4,765,345, below 8,388,608. The [finite resource check](../experiments/teachers/seven.py) uses only the frozen program constants.

The invariant is empty initially. On the next first flip $x$, a known mate is immediately collected. Otherwise the second flip probes the next new position $y$. Matching $x,y$ removes both. On a miss with no known mate for $y$, appending $x,y$ and trimming only the oldest entries preserves the invariant. If $y$ has an old mate, F1 repeats $y$ first, then collects that mate. The pending format can drop an old prefix, but the final seven positions now contain at most six survivors because $y$ was collected. The oldest-mate special code still identifies the mate before dropping that prefix. Removing an item from the ordered suffix never loses a surviving item more recent than the truncated prefix. No rank can retire with an unresolved copy.

Now take a later endpoint of a close pair. If the earlier one has already been collected the claim holds. Otherwise it is represented when the later one is flipped first. If the later one is flipped second, the earlier endpoint is either the current first card or in the preceding six positions of the processed prefix. Its entry is still present because the first flip found no mate. The controller thus collects a card of this rank at one of the specified endpoints. The last position as a first flip checks for a mate before switching to circular traversal. As a second flip it triggers any required replay before switching. A block consumes one turn per new position at most, including the extra turn for a replay after probing two positions. Fifty-two turns suffice for the traversal. ∎

The radius cannot be enlarged to eight in this statement. The [explicit board](../experiments/teachers/results/seven.json) enters the loop with both zeroes at positions 0 and 8 still hidden. This limits the lemma, not the possible strength of every board-specific bound.

### 3.2 From positions to return

Let $B_r$ be the positions of rank $r$ ever exposed in a logged pre-action frame. Let $\alpha_r$ be the largest number of those positions that can be selected with all gaps greater than seven. Greedily take the leftmost available position and discard the next seven indices. Replacing the first member of any optimal selection by the leftmost point preserves all subsequent gaps, proving the greedy count by induction. The lemma bounds the number of surviving known positions by $\alpha_r$. A collected pair accounts for at most two of them. Thus every completion of the hidden board gives

$$
k=\sum_r\left\lceil\frac{|B_r|-\alpha_r}{2}\right\rceil,
\qquad G_{\rm F1}\ge(6k-104)/104.
$$

Each of the at most 52 turns would cost two units on a miss. Each success adds six relative units. Earlier termination can only improve the bound. The argument ignores unknown ranks entirely. The recorded trajectory supplies the observations used for the bound, never information to F1 at execution time.

| Calculation | Mean return floor | Minimum mean gain | Strict wins certified |
|---|---:|---:|---:|
| [Initial radius six](../experiments/teachers/results/floor.json) | −0.667270 | 0.19655 | 2,599 |
| [All positions, radius seven](../experiments/teachers/results/seven.json) | −0.624193 | 0.23962 | 2,737 |

Bounds are rounded outwards. In 94 more files the strengthened floor equals the teacher score. The other 169 have no sign guarantee. This is a finite-archive statement, with no independence or random-shuffling assumption. A trivial upper bound on mean gain is 1.863821. The certificate does not identify F1's original completion rate.

## 4. What an imputed board can add

Assume a uniform shuffle and a teacher that cannot see hidden ranks. Conditional on the actions, displayed cards and feedback, unseen copies are exchangeable. In 128 logs the last flip exposes a new position that is not shown in a subsequent frame and the reward restricts its rank. We sample one allowed physical copy in those cases, then permute the remainder. This preserves multiplicities. Each reconstructed board reproduces the logged teacher's observations, rewards and end flags for all 104 steps. The new policy starts from a blank board. It receives only its own trajectory.

[One conditional draw per file](../experiments/teachers/results/board.json) gives F1 a mean of 0.631372 and 2,892 completions. Uniform random actions average −0.835814 and complete none, already a higher return than the logged teacher. Changing just the 24-bit controller to the old-order comparison gives 0.609814 and 2,830 completions. F1 gains 67 completions and loses five. The paired completion difference is 2.07 percentage points, with a 95% interval of [1.53, 2.63]. Intervals resample files together with the single completion drawn for each. They do not quantify every possible board or include training variation.

As a [sensitivity check](../experiments/teachers/results/frame.json), permanent pairs contribute even multiplicities. In a noninitial frame, one odd multiplicity denotes a first flip, none denotes a match and two denote a miss. The all-hidden initial frame is distinct. Replacing the reward input by this observable signal reproduces both controllers' actions and registers over 538,004 steps. The rule applies to the two controllers' legal paths. It need not describe a teacher that re-flips permanent cards.

## 5. Limits

These are two specialist programs. Their different uses of feedback matter. Counting exploits a correctness signal for recovery after a mistake. Pairing can infer the phase from the observation alone, freeing space for information it will not see again soon. Demonstration comparisons establish neither a training-matched advantage over PPO-GRU nor generalization of a learned architecture. The small differences against controls using identical address budgets and the occasions on which memory changes create failures are the more discriminating tests of each mechanism.
