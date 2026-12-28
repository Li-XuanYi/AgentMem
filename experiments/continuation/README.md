# Reproducing the continuation audit

[Protocol](PLAN.md) · [中文报告](../../docs/research/continuation/) · [Research note](../../paper/continuation.md)

Run from the repository root with Python 3.14, MiniGrid 3.0.0, Gymnasium 1.2.2, NumPy 2.4.2 and pygame-ce 2.5.7 as in the [previous environment](../errands/README.md#环境). Matplotlib 3.10 is only used for the figure. Unset BABYAI_DONE_ACTIONS. Keep Python assertions enabled. Set PYTHONHASHSEED to 0 before launching Python. AGENTMEM_WORKERS optionally sets process count. These commands regenerate the tracked results, so run them in order.

```powershell
$env:PYTHONHASHSEED='0'
python -B -m experiments.continuation.cohort
python -B -m experiments.continuation.tiny
python -B -m experiments.continuation.audit
python -B -m experiments.continuation.report
python -B -m experiments.continuation.verify
python -B -m experiments.continuation.figure
python -B -m unittest discover -s tests -p test_continuation.py
```

The final command requires only the standard library. It checks stored evidence, the summaries and small graph invariants. It does not rerun the simulator. The separate verifier reconstructs all physical frames after the intervention, reruns the saved individual and common routes in unmodified environments, and checks terminal times and native rewards. Lower bounds require rerunning the audit or inspecting its proof.

## Data conventions

- [Fresh pairs](results/fresh.json) and [selected historical pairs](results/retro.json) contain the actions up to the cut and the four expert interventions. `fast` is F with B already complete. `slow` is S with B pending. These names allow equality of the two optimal lengths. `tie` means **no strict preference reversal**, including cases with two nonzero margins of the same sign. `gap` counts identical actions after restoration up to the cut.
- [Fresh bounds](results/fresh_bounds.json) and [retrospective bounds](results/retro_bounds.json) give F, S, joint J and the interval in extra steps per pair. Under `bounds`, `starts` is the set of first labels in the relaxation, not a list of all optimal primitive actions. `witnesses` stores replayed routes, at most one per first action per arm. `word` for J ends at the second terminal. `times` gives the two actual hitting times.
- [Six simple situations and a shared-first case](results/tiny.json) are exhaustive, seven-action reference calculations with independent serialized native states. [Tiny audit](results/tiny_bounds.json) uses the same relaxation as the larger maps. The comparison in [report.py](report.py) checks all three objectives and the one-decision sign.
- [Summary](results/summary.json) keeps unknowns in each denominator. `witnessed_shared` is exploratory. It counts positive-cost pairs with saved individual optima sharing at least k actions. Absence of a witness is inconclusive.

## Why the projection gives a lower bound

Only empty-handed, non-strict GoTo continuations with no locked doors and no spawning objects are supported here. All targets must still exist at their cached coordinates. The cut faces none of B or C. In this domain every live transition checks the front cell. Drop refreshes all cached positions, even if the requested drop fails. Pickup and destruction can leave stale positions until that refresh. The initial bindings and object identities match across arms.

1. Map a full trajectory to an oriented pose and two remaining-goal masks. A stay covers blocked moves and omitted interactions. True moves advance through nonwalls. A tracked closed door or initial obstacle must have been cleared before traversal. Charge its first opening, pickup or empty-box toggle, then allow perpetual traversal. Untracked obstacles can be crossed for free. Extra traversal never makes the objective larger.
2. A first pickup of a mobile C before B can change its future location. Record its mask in a single hand. A tracked non-goal pickup reserves that hand too. A successful drop cannot be onto a wall, a door or a still occupied tracked cell. Allow a dropped target mask to match anywhere thereafter. Further moves of that mask can be ignored for matching. Copies sharing a mask have the same permissive option. Once B is paid, an as-yet unmoved outstanding C must be faced before a pickup, which already credits that C. Keep the initial cell as an extra possible hit even after removal.
3. At any real step a hit comes from a single object in the last position cache. Its full mask can include several leaves. The relaxed step can select that original mask or a relocated mask. If the real front is empty, an extra original hit only advances the relaxed monitor. This argument covers stale coordinates and overlapping descriptors. When B first hits, C is checked on that same step. Consuming hits is monotone, so each relaxed arm can stop no later than its real counterpart.
4. A simultaneous edge is charged once for each arm still live before the action. Any real plan therefore projects to a relaxed plan of no greater cost. Dijkstra search in [graph.py](graph.py) settles all ties. Tracking starts with mobile B cells and adds obstructions crossed by a best candidate for at most seven passes. Each pass is independently admissible. An incomplete search at 250,000 settled states cannot replace a previous complete bound. No solved graph yields an unknown result if a valid upper bound is also present unless the resulting interval contains both signs.
5. For first-action separation, use an exact individual cost on both sides. An optimal native word then projects to a relaxed optimum. The stationary label is expanded to cover all possible non-turn actions and a pickup label also permits a box toggle. Disjoint supersets certify positive one-decision cost. To certify zero, replay two individual optima starting with the same primitive action or certify zero permanent cost.
6. [Repair](repair.py) can rearrange interactions or add a short suffix. Its internal simulation and the static candidate planner supply suggestions only. [Audit](audit.py) counts only actual native successes as upper bounds. Intersect the crossed interval with the nested-route bound as shown in the [note](../../paper/continuation.md).

The initial solver was refined after screening by enforcing one occupied hand and blocking impossible drops. Witness repair was added to narrow intervals. These post-registration engineering changes used the same seeds and endpoints. They do not constitute independent replications. The final results correspond to the checked-in solver. The offline graph and environment copies are not part of an online memory budget.
