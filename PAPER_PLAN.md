# Paper plan

**Working title** — When the Next Action Can Wait, Can the Agent Forget?

**Format** — An empirical diagnostic with a finite-horizon proposition. The internal target is nine main pages for an ICLR-style manuscript, excluding references and appendix. This is a planning budget, with no venue formatting or acceptance claim. Six planned sections. Snapshot 2026-12-28.

## Claims and evidence

| Claim | Evidence | Limit |
|---|---|---|
| C1. A distinction can be free to hide now and costly to destroy. | [7 native reference rooms](experiments/continuation/results/tiny.json), especially shared_first, and the finite-delay proof. | A fully informed physical planner knows the pair, dynamics and prior. Only verifier progress is hidden. |
| C2. One-decision valuation misses future costs on at least 57 of 108 new matched pairs. | [Precommit 91cba59](experiments/continuation/PLAN.md), [all intervals](experiments/continuation/results/fresh_bounds.json), [cross-tabs](experiments/continuation/results/summary.json). | The pairs come from 6,144 seeds with deliberate matched interventions. They do not estimate incidence on unaltered trajectories. |
| C3. The fixed expert's two continuation options disagree with the optimal-efficiency diagnostic in both directions. | 11 flips at zero loss and 14 non-flips at positive loss. [All four returns per pair](experiments/continuation/results/fresh.json). | Value to that controller can still be real. No claim of improved deployment. |
| C4. Bound the magnitude on the entire matched set. | 65 positive, 33 zero, 10 unresolved signs. Mean 1.347–1.889 extra steps and 0.000592–0.000807 in native reward, retaining all unresolved pairs. | Identification bounds on a finite set, rounded to nearest. No population confidence interval. |

## Structure

1. **Abstract, 0.25 page.** Open with a question about deleting a bit. Give the two horizons, denominator, effect size and the conditional setting.
2. **Introduction, 1 page.** Lead with seed 581715 where even a 21-action optimal prefix can be shared. Follow with seed 580226 where a timeout under a fixed option coexists with zero loss after replanning. Introduce the two estimands.
3. **Prior work, 1 page.** Distinguish one-time information access, finite memory control and planning with a hidden goal. Explain the existing weighted hitting-time objective.
4. **Setup and analysis, 2.5 pages.** Define a common policy until distinguishing feedback. Prove cumulative Bellman regret up to restoration after k actions. Show that zero persistent loss requires a common optimal route up to the first terminal. Give an interval with a relaxed product graph and two native upper witnesses, and state observability limits.
5. **Experiments, 3.5 pages.** Give the registered selection cascade and the two comparators. Lead with exact small rooms, then the new block and common-history strata. Separate the exploratory prefix lengths and the 28 older selected cases. Quantify the mean cost, unresolved signs and scale. Report numerical and semi-formal solver checks. Account for costs and exclude online gains.
6. **Limitations and conclusion, 0.75 page.** Discuss missing natural frequency, partial observability, deterministic dynamics, prior shifts, and control-policy restrictions.

## Figure plan

- Figure 1 pairs two trajectory diagrams with their rollout decisions and cross-tabulation, rendered by [figure.py](experiments/continuation/figure.py). Show a common prefix with divergent continuations and an early terminal on a shared word. Make the different costs visible.
- Table 1 records exact seven-action reference values. Table 2 includes every fresh matched pair and historical-gap strata. Keep the selected retrospective examples in the appendix.
- A potential Figure 2 should show the cost of masking for k decisions with bounds at every k. Current shared prefixes certify only lower bounds on how long zero cost can persist.

## Citation plan

Anchor the task in [BabyAI](https://arxiv.org/abs/1810.08272) and [GoToSeq](https://minigrid.farama.org/environments/babyai/GoToSeq/). Compare [optimal information value](https://arxiv.org/abs/2610.40030), [external one-bit memory](https://arxiv.org/abs/2010.01753), [uncertain goals](https://arxiv.org/abs/1810.08159) and [weighted arrival times](https://arxiv.org/abs/1003.0722). Avoid any priority claim on the underlying objective or search algorithm.

## Reviewer feedback

Initial reviewers asked for independent native enumeration, unresolved counts and effect sizes. They rejected using full-map values directly as online write labels. All three are same-family assessments. The preliminary independent code audit found no blocking issue and requested explicit naming of non-flips.

An independent outline review scored flow, evidence, experiments, positioning and budget 8/7/7/6/7. The [draft](paper/continuation.md) now distinguishes the two time intervals, gives all 11 unresolved one-decision labels, and derives the tighter bound on three named seeds. The separate evidence review accepted the existence and two-way mismatch claims. It regarded protocol compliance as only partially verified from result tables and rejected any online performance inference. The protocol commit and reproducer are linked for readers to audit. None of these scores measures method novelty.

## Next steps

Verify the duration effect on a second benchmark where users actually compress histories. Hold the future observation process and action budget constant. Compare an always-write baseline under the same capacity and a current-decision value estimate. Predefine minimum relevant effect and transfer cost before making a systems claim. Keep the present diagnostic separate from the [learned event rule](docs/research/loops/) whose advantage over the original expert vanished against simpler alternatives.
