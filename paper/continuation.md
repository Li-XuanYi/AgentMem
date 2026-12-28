# When the Next Action Can Wait, Can the Agent Forget?

*Research note · AgentMem · Working draft*

## Abstract

Does an agent need to retain a fact if it can take the next action without it? We compare hiding a past event for one decision with erasing it until the environment distinguishes the histories. We construct two histories with matching physical states but different task progress and give both planners the map. Among 6,144 new BabyAI-GoToSeq seeds, 108 pairs pass the handoff criteria. In at least 57 pairs, a first action is optimal in both histories, yet a controller deprived of the distinction until natural feedback must take extra steps. In 11 other pairs, the better of two expert interventions changes with history even though an optimal controller can forget for free. Accounting for all unresolved pairs, persistent erasure costs 1.35 to 1.89 actions on average across the 108 pairs. The experiment measures conditional efficiency on constructed histories. Both controllers can complete the tasks.

## 1. Two ways to be wrong about a memory

An agent must visit a red key and a ball, then a purple door and a grey key. At handoff it has visited the red key. Did it incidentally visit a ball along the way? In one history it did. In the other it did not. The two histories now agree on the physical state and the preceding 53 actions.

In both histories, skipping the expert's scheduled visit to a ball finishes in 142 total actions. Keeping it takes 190. Even a controller that replans optimally can share 21 more actions. Yet the event has value. From handoff, informed plans take 49 and 51 actions. The best common continuation takes 51 in both histories. Forgetting costs one action on average.

The converse occurs on another map. Skipping an obligation in one history causes the expert to time out. But the shorter optimal route ends after seven actions that also begin a 25-action optimal route for the other history. If the episode continues, the controller knows what remains. Forgetting costs nothing.

![The two examples and the complete cross-tabulation](../docs/research/continuation/audit.png)

*Figure 1.* Seeds 581715 and 580226, selected after measuring the full block. The panels show feasible optimal prefixes. Their length need not be maximal. Expert preference refers to comparing two externally imposed choices under a fixed continuation controller.

## 2. What information is removed?

Let F and S share a deterministic physical state, task specification, time remaining and future transition law. A prior event has discharged subgoal B in F only. Both have finished A. The remaining suffix C requires one or two visits. S starts checking C when B is discharged, including on the very same action. F checks C immediately. Both planners know the physical map, dynamics, the pair and its uniform prior. Only the informed planner knows which progress state is real. No hidden identifier, surviving stack or random seed encodes the erased distinction.

We require success in each history by the native deadline. Before either history terminates, the same actions produce identical physical feedback and zero reward. Because C is monotone and both sides use the same object bindings, F completes no later than S on any sequence solving S. When one history terminates, the other can use its continued existence as information. Thus any deterministic controller without the bit is represented by one action word stopped at different times. Randomization over feasible words cannot improve their minimum expected cost.

This setup separates three questions. A fixed controller can prefer different options in F and S. A more capable controller can sometimes take an optimal action without the bit if the bit is restored immediately afterward. A controller compressing its history may have no such restoration channel.

## 3. How long can the bit be hidden?

Let $d_i$ be the individually shortest remaining duration in history $i$. For a word $w$ completing both, let $t_i(w)$ be its first success time on side $i$. Define

$$
J = \min_w [t_F(w)+t_S(w)],\qquad I_\infty = (J-d_F-d_S)/2.
$$

**Proposition 1.** Under these information and completion constraints, $0\le I_\infty\le(d_S-d_F)/2$. It is zero exactly when an optimal F word is a prefix of some optimal S word. Otherwise it is at least half an action.

*Proof.* Each duration is bounded below by its individual optimum. A shortest S word also completes F, so $J\le2d_S$. Equality to the sum of individual minima requires attaining both simultaneously. F finishes first or jointly, which gives the prefix condition in both directions. Durations are integral. This zero-versus-positive distinction also holds under every strictly interior prior for the same two histories. The magnitude depends on the prior.

**Proposition 2.** Suppose the agent recovers the bit after $k$ decisions if both histories are still live. Its excess expected cost $I_k$ is monotone in $k$. It equals the minimum, over feasible common prefixes, of

$$
\frac12\sum_{i\in\{F,S\}}\sum_{j=0}^{\min(k,t_i)-1}
\left[1 + d_i(x_{j+1}) - d_i(x_j)\right].
$$

Here $x_j$ includes time and the latent progress for side $i$, $d_i$ is the remaining optimal duration at that state and terminal distance is zero. The common word can extend past the first terminal on the surviving side. One may complete optimally on that side once survival reveals its identity.

*Proof.* Fix the decisions before restoration. The optimum afterward is the remaining shortest distance per live side. Subtract the initial distances and telescope. Each summand is nonnegative by the shortest-path inequality. Later restoration restricts the feasible policy class, proving monotonicity. Zero cost through $k$ decisions requires and suffices for optimal words sharing their first $k$ commands, or a common optimum through an earlier terminal. Thus a common optimal first action proves $I_1=0$ but leaves $I_\infty$ undetermined.

The timing matters for memory systems. A short period of retrieval failure may cost nothing even where a permanent deletion at that same instant is harmful. The equations describe the cost of a missing distinction, not an online algorithm for deciding where to store it.

## 4. Constructing and checking pairs

We use [BabyAI](https://arxiv.org/abs/1810.08272) and the [official GoToSeq environment](https://minigrid.farama.org/environments/babyai/GoToSeq/) in MiniGrid 3.0.0. The [protocol](../experiments/continuation/PLAN.md) was committed as [91cba59](https://github.com/Li-XuanYi/AgentMem/commit/91cba594f4bc0f684fa6ab3ac2b0bffdbdc0e4df). In each seed 580000–586143 we look for the first qualifying side view of B along the [BabyAIBot](https://github.com/Farama-Foundation/Minigrid/blob/v3.0.0/minigrid/utils/baby_ai_bot.py) execution of A. We pause the bot for two actions. In F the agent turns to B and back. In S it executes two physical no-ops. The intervening views do not enter the bot's map. The task verifier sees both actions.

Of 6,144 seeds, 5,099 lack the required instruction structure, 697 have no opportunity, and 22 lack a handoff. An earlier match removes 92, an A match during the intervention removes 31, missing B separation removes 88, and partial credit for C removes 7. All 108 remaining pairs match on physical state, object identities, observations, time and bindings at handoff. Selection ignores subsequent returns. We independently replay every physical frame from restoration to handoff and every saved upper witness. At handoff we compare the sign of the native reward difference between skipping and keeping the scheduled B block under each history. A flip requires opposite strict signs. No flip includes ties and same-direction preferences.

**Certification.** A synchronous shortest-path search charges each action once per live history. A relaxation tracks oriented position, remaining goals, some obstructions, hand occupancy and permissive relocation of dropped targets. A real hit can be projected to a cached original cell or a previously moved object's mask. Multiple clauses can match one object. Extra traversal or credit can only advance the relaxed monitor. The [projection argument](../experiments/continuation/README.md) details stale coordinates, pickups and drops. Every upper route must succeed in the original simulator. We refined hand and drop constraints and added route repair after inspecting initial intervals. Only the final bounds enter the table.

For independent lower and upper bounds $l,u$ on each objective,

$$
\max(0,l_J-u_F-u_S)\ \le\ 2I_\infty\ \le\
\min(u_J-l_F-l_S,\ u_S-l_F).
$$

The last term uses Proposition 1. It tightens the upper endpoint in three new pairs. For seeds 580598, 581147 and 583668, $(u_S-l_F)/2$ equals $(72-44)/2=14$, $(69-48)/2=10.5$ and $(62-58)/2=2$, respectively. Direct crossed bounds alone give 15, 13 and 4. A shared first action on two verified individual optima proves zero one-decision loss. Positive one-decision loss requires disjoint supersets of optimal first actions with both individual costs exact. All other signs remain unresolved.

**Independent reference.** An independent implementation expands all seven native actions by search depth on seven constructed rooms. Its 21 individual and joint optimum values agree exactly with the audit. Each tuple below is $(d_F,d_S,J)$. On the last room removing pickup raises the S optimum from 3 to 7.

| Room | Optima | Persistent cost |
|---|---|---:|
| on_route | 1, 6, 7 | 0 |
| detour | 3, 7, 13 | 1.5 |
| shared_first | 3, 5, 10 | 1 |
| same_step | 3, 3, 6 | 0 |
| overlap | 4, 4, 8 | 0 |
| two_targets | 4, 6, 10 | 0 |
| move_b | 3, 3, 6 | 0 |

## 5. Results

The audit determines 98 of 108 persistent signs and 93 exact costs. The one-decision signs are 91 zero, 6 positive and 11 unresolved. The following rows partition the same cohort twice.

| Comparator | Persistent positive | Zero | Unresolved |
|---|---:|---:|---:|
| One decision costs zero | 57 | 33 | 1 |
| One decision costs extra | 6 | 0 | 0 |
| One decision unresolved | 2 | 0 | 9 |
| Expert preference flips | 51 | 11 | 9 |
| No flip | 14 | 22 | 1 |

At least 57/108 pairs (52.8%) incur a cost hidden from one-decision valuation. Their lower bounds sum to 122.5 expected actions. Among 71 flips, 11 are certified unnecessary for optimal efficiency, while among 37 non-flips, 14 miss a positive cost. Taking all unresolved cases against either interpretation gives a disagreement rate between 25/108 and 35/108 for this particular binary expert indicator.

| Identical actions before handoff | Pairs | Positive | Zero | Unresolved | Positive with zero one-decision cost |
|---|---:|---:|---:|---:|---:|
| All | 108 | 65 | 33 | 10 | 57 |
| At least 16 | 74 | 40 | 24 | 10 | 35 |
| At least 32 | 54 | 29 | 17 | 8 | 26 |
| At least 64 | 30 | 14 | 10 | 6 | 14 |

These strata overlap. In an exploratory **post-handoff** analysis, stored optimal paths share at least eight further actions in 22 positive-cost pairs and at least 32 in two. The stored routes may understate the longest feasible common prefix. We make no claim that these are the earliest mandatory branching times. A separate retrospective set of 28 pairs selected for flips yields 23 positive, 4 zero and 1 unresolved. It is excluded from all new-block estimates.

The mean cost over all 108 pairs lies between 1.347 and 1.889 actions. Each common witness earns more than 1 in summed native rewards, ruling out an improvement in expected reward by sacrificing a history. The reward difference per pair equals $0.9 I_\infty/H$ for the native horizon $H$. Averaging the endpoints yields 0.000592 to 0.000807 reward units lost. These are rounded identification bounds, not sampling intervals. [Results and per-pair witnesses](../experiments/continuation/results/summary.json) retain every unresolved case.

## 6. Scope and related work

[Information value for retrieval](https://arxiv.org/abs/2610.40030) evaluates the attainable return of a decision with different information sets. Our one-decision comparison gives the controller access to the distinction again for later actions. The persistent comparison removes that recovery channel. [Goal-uncertain planning](https://arxiv.org/abs/1810.08159) already models information gained at a candidate goal. [Weighted arrival-time objectives](https://arxiv.org/abs/1003.0722) already optimize sums of first-hit costs. We use a directed product of physical and verifier states and do not import metric approximation guarantees. [External memory control](https://arxiv.org/abs/2010.01753) already studies finite writable memory. Our contribution is an auditable comparison of these two erasure durations and an expert proxy on paired task histories.

**Why the labels do not automatically transfer.** Consider two equally likely maps, independently of the history bit. An agent chooses a corridor once and cannot return. Each entry gives the forced arrival times (F, S). The agent without a map observes no distinguishing signal before it chooses.

| Example | Map | Left | Right |
|---|---|---|---|
| A | 1 | (1, 4) | (3, 3) |
| A | 2 | (3, 3) | (1, 4) |
| B | 1 | (1, 10) | (5, 11) |
| B | 2 | (2, 10) | (1, 6) |

In A, knowing the history saves half a step on either known map. Without a map the two actions have equal expected duration even conditional on history. The bit saves zero. In B, on each known map the same corridor minimizes both times, so the bit saves zero. Without a map, retaining the bit gives an expected duration of 5 by choosing left for F and right for S. Either fixed choice takes 5.75 on average. Thus full-map value is neither an upper nor a lower bound on partial-information value. These are abstract counterexamples, separate from the native experiments.

The unconditional frequency of these events is unknown. The experiment does not estimate the cost of storing the map, finding the event, or competing for slots across tasks. The next test requires equal-capacity writers, unseen tasks and a fixed observation process. No improvement in online success or transfer follows from the present result.
