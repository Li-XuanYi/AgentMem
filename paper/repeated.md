# The cost of handing off more than once

## Abstract

An agent that can hand off a job once at any chosen time may fail when asked to hand it off twice. We give a deterministic separation for static jobs with four possible probe replies. A single handoff anywhere takes at most two bits. Repeated handoffs require $n/3+O(1)$ bits for jobs with $4n+1$ actions. On all 120 boards of POPGym MineSweeperEasy, a six-message handoff that preserves every win of a success-optimal planner forces the next handoff to use at least ten messages. Another grouping into six messages preserves the same 102 wins with at most seven messages at each remaining step. We explain the difference with checkable constraints on sets of earlier merges. They locate a reason a particular encoding fails. Adding these constraints to an existing SAT solver did not improve its success rate.

## Motivation

Consider an agent whose working context is cleared between tool calls. It can save space by relying on a future reply to recover a distinction between histories. That recovery may itself create more cases than the *next* context can represent. A local test of whether the agent can finish with unrestricted memory after one reset overlooks this second bottleneck.

![Next handoff capacity and paired gains and losses](../docs/research/repeated/boundaries.png)

*Figure 1.* Left, each point pair describes one frozen first grouping. We minimize the second message alphabet over every legal next choice, with unrestricted memory thereafter. The dashed line is eight messages. Right, changes relative to a controller maximizing exact replay of the original winning scripts. “Protect all” accepts changes preserving every current win. “Keep count” accepts changes preserving at least their number. “Reorder” is a separate search from a different initialization.

## Two safe merges that cannot coexist

A worker sees a clock and a code. At each step it chooses an action, receives a reply and sends a code to the next worker. All other working state is erased. Every job requires a known set of action labels, each exactly once. Its reply function is deterministic and static. Jobs and replies may differ across worlds. The offline compiler knows the model. The worker cannot inspect the world. We protect all jobs specified in advance.

With two codes and two actions left, consider four histories. The table gives the reply for each required action and a dash elsewhere. The old process may distinguish all four histories.

| History | a | b | c |
|---|---:|---:|---:|
| U | 0 | – | 0 |
| V | 1 | 0 | – |
| W | – | 0 | 1 |
| Z | 0 | – | 0 |

If U and V share a code they must start with a. Their final actions are c and b. If W and Z share a code they must start with c. Their final actions are b and a. Each first code by itself is safe. Together they require three different final actions, so two final codes cannot suffice.

Either equality alone is feasible at width two. Keep U and V together with Z, use a, and send W through b then c. Alternatively group W and Z together with U, use c, and send V through b then a. U and Z are distinct public histories with identical residual work. All four histories can be reached by prefixing the same two inspection actions, returning the two bits of the history index. The two inspections can themselves be chained at width two up to the disputed boundary for either feasible grouping.

The correct negative feedback is a disjunction. Split U from V **or** W from Z. Neither split is individually necessary. Any rule that tests each current group separately against its own future address budget misses this obstruction. This differs from the [single handoff](obligations.md), where each proposed code can be tested on its own.

## A constant-alphabet separation

Let $x,y$ be independent arbitrary binary strings of length $n\ge 1$. Each world also specifies unconstrained bits $r_1,\ldots,r_{4n}$ with $r_0=0$. Its required actions are

- one probe $(t,r_{t-1})$ for each $1\le t\le4n$, with reply $(z_t,r_t)$ where $z=xyxy$,
- one answer $(\mathrm{end},r_{4n},[x=y])$, with constant reply.

The action labels contain the position, not the input strings. Reordering legal operations leaves their outputs unchanged. The task is deterministic and must succeed on every world. A preinstalled shared program can depend on the cut schedule and $n$.

**Theorem 1.** For any single prescribed handoff after a probe, at most four messages suffice. With handoffs at the three block boundaries $n,2n,3n$, the respective numbers of messages $K_1,K_2,K_3$ satisfy

$$
\prod_{i=1}^3\left\lfloor K_i/2\right\rfloor\ \ge\ 2^n.
$$

Even if a handoff is required after *every* probe, $2(2^{\lceil n/3\rceil}+1)$ messages per handoff suffice. Thus a single-handoff requirement of at most two bits at every position coexists with a repeated-handoff requirement of $n/3+O(1)$ bits. Width counts logical codes. A free clock strengthens the lower bound. Storing the clock explicitly would add at most $\lceil\log_2(4n+2)\rceil$ bits to the construction.

**Proof.** Before the first $xy$ is complete, a single handoff need only send the current route bit. The second $xy$ remains available in full. Later, send the route bit and the previously computed equality bit. The processes before and after this one handoff can use unrestricted scratch memory.

For repeated handoffs, any strategy winning on all worlds must use the probes in order. After a legal prefix of length $t$, any jump past $t+1$ would require a route bit that has not yet been observed. For either guess, changing that bit preserves the prefix and makes the jump illegal. The same argument with the final route bit postpones the answer until the end. This argument is about the agent's information. In a known world the probes could be executed in any order.

At each of the three cuts the next action must expose the last route bit in its label. Hence the codes reachable for bit 0 and for bit 1 are disjoint. Fix each boundary bit to the one with the smaller code set and fix all other route bits arbitrarily. These choices are jointly allowed because all route strings occur. At most $\lfloor K_i/2\rfloor$ codes at boundary $i$ remain available.

Run the controller on all $2^n$ diagonal inputs $(x,x)$. If two distinct diagonal inputs $(x,x)$ and $(y,y)$ have the same triple of messages, run the controller on $(x,y)$. Block one agrees with the first diagonal run. The shared first message lets block two follow the second diagonal run. The shared second message lets block three follow the first, and the third message lets block four follow the second. The controller falsely answers equal. Thus all triples are distinct. The argument also permits extra handoffs inside blocks.

For the upper bound, split the bit positions into three consecutive chunks A, B, C of sizes at most $\lceil n/3\rceil$. In the first copy of $x$ store A. In the first copy of $y$ check A and store B. In the second copy of $x$ check B and store C. In the final copy of $y$ check C. Once a discrepancy occurs retain one permanent failure symbol. Each comparison finishes before storage of the next chunk begins. The route bit doubles the code count. The clock tells the worker which slot to read or write. $\square$

This is a deterministic zero-error statement. Random fingerprints with nonzero error change the problem. The route bits force a worst-case order and the labels themselves grow with the horizon. The proof uses the classical [communication lower bound for equality](https://cs.uwaterloo.ca/~eblais/cs365/w26/communication) in a task where legal operations commute. It gives a separation between two ways of accounting for memory. It does not establish a new general communication lower bound.

## The first compression can waste the next budget

A four-step example makes the allocation trade-off exact with a larger reply alphabet. In world $(x,y)\in[N]^2$, $N\ge 2$, two distinct actions P and Q return $x$, R returns $y$, and exactly one answer label $A_{[x=y]}$ must be executed. Use the fixed order P,R,Q,answer. In isolation the three handoffs require respectively 1, 2 and 2 messages. At the first handoff Q can restore $x$. At the second handoff either answer may still be needed for a fixed $x$.

If the first handoff uses only one message, the second needs $N$ to encode $y$. With an allowance of $2\le M\le N$ first messages, the minimum second capacity is $\lceil N/M\rceil+1$. For any proper class $C$ of $x$ values sharing a first code, the second code must distinguish all $y\in C$ and one outside case. Otherwise Q can return the same $x$ and the answer will be ambiguous. Balance the classes and send the local index of $y$ or an outside symbol. Q restores $x$ and hence identifies the class. The same second alphabet works across classes. Using only one class would require $N$, which cannot improve the bound.

For $N=k(k-1)$, $k\ge2$, even unrestricted reordering cannot bring the peak capacity below $k$. Reading R first requires distinguishing all $y$ immediately. Starting with P or Q gives at most $K$ first classes. Within a class $C$, reading the other copy of $x$ next requires retaining every distinct $x$ until $y$ arrives. Reading $y$ next requires at least $|C|$ distinct codes by the same-input continuation argument. The answer cannot be selected before both values have been seen. Thus $N\le K^2$ and $K\ge k$. The balanced construction attains $k$.

## What the writer can learn from a failed continuation

Let $i$ index protected worlds, $S_i$ the remaining action set, and $r_i(a)$ the reply in world $i$. The writer sees a public history and assigns a code. Worlds with the same history are inseparable. A layer maps the code to an action and the pair of code and reply to another code. Conditional on a successful prefix, every protected row must execute a permutation of its remaining set. Changing action order is allowed.

For a proposed grouping $G$, choose one common action for each group. For each group and each occurring reply, collect all its rows into an indivisible new block, remove the chosen action, and consider a new single handoff. Two blocks conflict if no common worker with unrestricted subsequent scratch space can complete them. This test uses the [blocked-subset criterion](obligations.md). In brief, when remaining sets differ, take any common required action whose replies differ. Partition by reply and recurse. A stuck nonuniform subset is a certificate because every operation already consumed on its path was common and had a constant reply there.

**Proposition 2.** If every legal tuple of first actions produces $K+1$ pairwise conflicting new blocks, no continuation with a second width of $K$ can keep all of the proposed merges. The same exclusion applies to any grouping that keeps each designated component together, including one that coalesces some components.

**Proof.** The next code is a function of the old code and the new reply. Each block must therefore remain together. With $K$ codes two of the $K+1$ blocks must collide. A successful continuation from such a collision would be a common worker and contradict the conflict test. Coalescing whole components only ties additional action and transition choices. Restricting a successful worker to any subset of rows would also give a successful worker on those rows. Thus we may remove rows while the certificate persists and require that at least one retained component be split. $\square$

This gives a disjunction over old writing decisions. It remains sound under a common bijection of action labels and action-wise coarsening of reply labels, provided the matched rows have exactly the corresponding obligations and the same or tighter budgets. A worker with finer replies can map them to coarser ones and simulate any successful coarser worker. An arbitrary change of prefix alters the obligations and requires a new check. The experiments use row restriction on a single model. Cross-task transport remains a theoretical implication.

### Relation to controller synthesis

A controller of this form is a layered finite-state controller. SAT encodings for [small-memory POMDP policies](https://arxiv.org/abs/1511.08456) and [inductive synthesis of finite-state controllers](https://proceedings.mlr.press/v180/andriushchenko22a.html) already use constraint solving and conflict information. Our question is what an earlier merge can be blamed for when future response-dependent code reuse fails. A projected obstruction names specific ties that cannot hold together even under alternative orderings. We do not claim a general advance in SAT or a learned memory architecture.

There are two distinct uses of a model here. The standard multipass equality argument fixes a stream order in advance. Our construction gives every world an unordered legal action set, then proves that all zero-error controllers are forced to realize the same order by uncertainty about the route bits. This distinction matters on the board task, where many orders really are feasible. In controller synthesis, ordinary conflict learning can discard a candidate controller or a family of completions. Our certificate instead quantifies over *every* legal tuple of the next actions and identifies a sufficient combination of public-history ties that obstructs a later budget. A different program with the same ties inherits that particular bound. This projection has explanatory value even when the solver already learns equally strong constraints internally.

## Native evaluation

We keep the [two earlier planners](obligations.md) and their winning sets fixed. In [POPGym](https://arxiv.org/abs/2303.01859) 1.0.7 MineSweeperEasy, all 14 safe cells must be opened within 14 clicks on a four-by-four board. Every successful path meets the static-job assumption. The success-optimal prefix comes from a planner that wins 102 of the 120 equiprobable boards. The other planner greedily minimizes the risk of a mine and wins 95. We charge the new code after each reply, allow a public clock and keep the original prefix controller outside the suffix budget. We compile on the complete model. The assessment covers this finite population, with no held-out tasks or boards.

### Three different optimization questions

1. **Frozen first grouping.** Fix the historical partition, require every original win, and minimize the number of second messages over first actions and second encoders. After that cut allow arbitrary storage. This is a conditional minimum.
2. **Exact replay.** Optimize a new encoder and worker jointly at a fixed width. Count a world only if every action of its original successful script is recovered. The integer upper bound and the executable policy give the optimum for this objective.
3. **Reordered completion.** Permit any order and count every actual win. Our search yields a feasible lower bound on the maximum count. The 54-script optimum and the 68-board witness concern different objectives. The latter is compared with the realized 54 wins of the particular replay program.

The [residual jobs](../experiments/repeated/results/rows.json) include the exact clues, obligations, replies, history IDs, frozen codes and original suffixes. The [verification protocol](../experiments/repeated/README.md) describes how to check the lower witnesses and replay the upper witnesses without relying on a SAT status line.

### Same immediate cost, different future

We froze the actual first groupings from the [previous study](../experiments/obligations/results/proofs.json). Given each grouping, we enumerated all common next actions, including those yielding identical replies. For every action tuple we computed a clique lower bound on the next code count and a feasible grouping upper bound. Their minima agree in all seven reported cases. The checks use [a separate enumerative conditional planner](../experiments/obligations/reference.py). After the second message the worker may use unlimited scratch space.

| Planner | Cut after step | First messages | Next messages needed | First-action tuples |
|---|---:|---:|---:|---:|
| Optimal | 7 | 6 | 11 | 24 |
| Optimal | 8 | 7 | 14 | 2 |
| Optimal | 9 | 7 | 11 | 16 |
| Optimal | 10 | 6 | 10 | 4 |
| Greedy | 7 | 7 | 15 | 2 |
| Greedy | 8 | 7 | 16 | 1 |
| Greedy | 9 | 8 | 15 | 8 |

These are properties of particular minimum-size encoders. At step 10 the SAT program marked *six_first* in [the deployment ledger](../experiments/repeated/results/audit.csv) uses the same six initial labels in a different partition and at most seven labels thereafter. It wins exactly the same 102 boards. This is a difference of at least one whole bit at the second boundary, even though the first boundary uses the same number of labels. We have not settled whether a common width of six suffices at this cut.

### A conflict requiring two different groups

After step 11 there are 100 protected public histories for the optimal planner. Number them from zero in lexicographic order of replies. At a budget of six, each of the equalities $c(0)=c(23)$ and $c(17)=c(87)$ is compatible with keeping all 102 wins. Requiring both is impossible. The [certificate](../experiments/repeated/results/witness.json) keeps 14 entire history blocks containing 16 boards. Under the two equalities, only 21 candidate partitions survive the local feasibility tests. Across 178 first-action choices, none admits a six-rule cover on the next layer. One rule consists of a second action and a final action for each of its three replies. Enumerating every such rule allows a direct check without SAT. Restoring all rows, six first codes, seven second codes and five final codes suffice. Dropping either equality instead allows six throughout. The second budget is therefore the binding one. This is a post hoc example. Both six and seven labels fit in three bits.

### Midpoint results with repeated resets

At the primary start, after step 7, the worker has seven actions left and eight codes per layer. The code plus a reply determines the next code. The common worker table occupies 224 bytes using one byte for the action and three for successor indices at each node, including padding. The initial codebook stores a byte per protected history, 54 or 95 bytes, excluding the original prefix tree and its indexing. The worker logically carries three bits between steps. Program memory and the public clock are additional resources.

| Prefix | Exact replay optimum | Reordered wins | Gained / lost vs replay | Mean return, replay / reordered |
|---|---:|---:|---:|---:|
| Optimal | 54 | 68 | 25 / 11 | 0.44375 / 0.54063 |
| Greedy | 39 | 56 | 23 / 6 | 0.27475 / 0.50516 |

*Exact replay* maximizes how many original winning action strings can be reproduced. The witnesses also win exactly that number of boards. They do not bound the success of controllers free to change actions. For the optimal prefix, keeping the same subset of winning scripts under each independent single-cut test gives an optimum of 55. Two 15-board obstructions to consecutive handoffs at steps 9 and 10 lower the joint optimum to 54. Each is feasible at every individual cut. Deleting any one board from either makes the consecutive pair feasible. The [integer checker](../experiments/repeated/fixed.py) verifies both upper bounds and matching tables.

The constructive search fits a layer by considering an action and a three-way successor map for each code, using an exponentially discounted score for the number of required cells still missing at the end. A second pass uses subset dynamic programming to propose a winning path for one failed board, penalizing edits to nodes used by existing winners. It measures actual wins before accepting the proposal. It is an exploratory search with one selected seed per prefix. Its 68 and 56 wins are achievable lower bounds. The exact maxima under unrestricted reordering are unknown. The programs have been [replayed on the native layouts](../experiments/repeated/results/audit.csv), caching identical complete sequences.

### Protecting previous decisions

As a separate post hoc comparison we initialized both updates from the same exact-replay witness. We gave each rule 4,000 proposals per prefix. The first rule accepts a change only if every previously successful board remains successful. The second accepts it whenever the total number of successes stays level or increases. At seed 52 the former gives 57 and 41 wins, with no previously won board lost. The latter gives 63 and 43, losing three and four prior wins. In [five additional starts](../experiments/repeated/results/starts.json), seeds 53 to 57, the first rule always reaches 57 and 41 wins. The second gives 61–62 and 41–48, losing four and zero to four original wins respectively. These runs vary optimization randomness on the same finite population. Protecting every enumerated win makes absence of damage a design invariant. The empirical question is how much improvement remains possible subject to that invariant.

### Cost of the explanation

Across seven width-eight comparisons the same SAT backend, either alone or given a projected clause before search, solved one instance and returned unknown on six at a nominal 50,000-conflict cap. The direct runs took 56.06 seconds combined. Adding the clauses took 63.15 seconds in the solver path plus 23.73 seconds constructing the certificates. These are single-run local measurements. There is no observed acceleration. Across the reduced instances, all 158 legal action tuples have nine-block witnesses. At the optimal prefix's step 10, just 15 of 96 histories already witness the incompatibility of retaining all the designated merges. Generalizing this negative evidence is the explanatory result.

## Limitations

The single-step separation is deterministic and exact. It uses repeated data, mandatory actions and an information pattern that forces order. The native example covers a short game in which an offline compiler knows all possible worlds. At the primary midpoint, width eight remains unresolved for full preservation. Model-based repair can lose earlier wins and the cost of discovering conflicts can dominate the saved search. We have not shown that a long-running language agent can infer the protected rows, learn these obligations across tasks, or detect their failure under changing tool replies.
