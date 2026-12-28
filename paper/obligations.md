# Which histories can an agent forget while finishing its work?

## The handoff problem

A writer sees a public history $h$ and emits one of $K$ messages. It cannot see which of the finitely many worlds consistent with $h$ is real. A new worker sees only this message, then the responses to its own actions. A protocol, its static program, and a new workspace are available to the worker. We measure the one-time communication cost $\lceil\log_2 K\rceil$. There is no free copy of the response immediately before the handoff. This model does not bound the worker's memory between subsequent actions.

Use one row $i$ for each protected execution. Each row supplies its history $h_i$, a finite set $S_i$ of remaining actions, and a symbol $r_i(a)$ for each $a\in S_i$. Success means executing exactly that set, once each, in any order. Responses are deterministic and independent of order. Histories may have several rows. The guarantee is simultaneous success on every protected row. We assume a common remaining horizon, as in a handoff between two steps of a fixed-length job.

A job may include actions the worker can use to distinguish its possible responsibilities. Discarding the identity of a job can then be safe even when the worker must eventually execute very different actions. The question is whether all the information needed for the rest of the job will arrive in time.

## A certificate for deletion

Call a subset $B$ of rows **blocked** when its obligation sets differ, yet every action in $\bigcap_{i\in B}S_i$ has a constant response on $B$. An empty intersection satisfies the second condition. Any worker starting with one message for all these rows must fail somewhere in $B$. Its actions on the common transcript must belong to the intersection. Even exhausting this intersection gives it no way to know how to finish.

**Theorem 1.** A collection of rows can share a message exactly when it has no blocked subset. Starting with the whole collection, accept a group with identical remaining sets. Otherwise, choose *any* common action whose response varies, execute it and recurse within each response class. If none exists, return the group as a certificate of failure. This algorithm decides feasibility without backtracking over action orders.

**Proof.** A blocked subset stays impossible when extra rows join it, by restriction. Conversely, every action consumed on the way to a node was common to that node's rows and had the same response on all of them. Removing these actions from the original sets preserves inequality of sets and removes no distinguishing action within the node. A failed node is therefore blocked in the original input. Each split strictly reduces the number of rows in every child. If no node fails, each leaf executes its identical remaining set in canonical order. This constructs the worker. $\square$

A useful implementation scans the original sets at every node. An already used action cannot be picked again as a splitter because its response is constant below that node. The decoder must still remove the used actions at a leaf. With $n$ rows and $m$ action labels, a direct scan costs $O(mn^2)$ for a proposed message class. Paying for this check does not solve the problem of finding a minimum partition.

**Corollary.** On histories, put a hyperedge $\{h_i:i\in B\}$ for every blocked $B$. A valid encoder is exactly a coloring with no monochromatic edge. A singleton edge means that even the full public history is insufficient for the protected target. Given an infeasible color class, the failed node gives a valid cut. Removing redundant histories while maintaining infeasibility yields an inclusion-minimal cut. Repeated exact optimization with these cuts terminates on finite input. Each restricted optimum is a lower bound on the required number of colors. Any decodable coloring is an upper bound. If protection is selective, the cut must be conditioned on the protected rows. Applying an unconditional history cut after dropping some of its rows can exclude valid codes.

## Why two histories at a time are insufficient

Take $n\ge 3$ jobs, each with its own observable history. For every pair of jobs make a distinct action required exactly by that pair, with a binary answer identifying the endpoint. Every job requires $n-1$ actions. Any pair can share a message by doing their shared action first. No triple has a common action. The pairwise incompatibility graph is empty, while the exact cost is $\lceil n/2\rceil$ messages. A collection of pairwise tests can thus report zero bits when an arbitrarily large message is necessary.

**Size of a certificate.** Suppose $B$ is inclusion-minimal among blocked sets of rows and $|B|\ge 3$. Each deletion of row $i$ must expose a distinguishing action common to all the other rows, absent from $S_i$. To see why, if the others have unequal sets this follows from minimality and blocking. If their sets are identical, deleting any one of those others leaves two types and the original intersection, with all responses constant, contradicting minimality. The exposed actions are distinct for distinct omissions. Hence $|B|\le m$ and $|B|\le 1+\min_{i\in B}|S_i|$. A minimal history cut is the projection of some minimal blocked row set, so the same common-horizon bound applies to it. At one remaining action, checking pairs suffices.

The bound is tight. For $n\ge 3$, give job $i$ all $n$ actions except action $i$. On action $j$ let the reply be one exactly in job $j+1$ modulo $n$. In any proper nonempty subset of jobs with at least two members there is a missing $j$ whose successor belongs to the subset. Action $j$ is common and isolates its successor. The full set alone is blocked. This example also rules out any fixed order of local compatibility tests independent of the horizon.

## Scope

The completion guarantee can fail under changing replies, side effects, prerequisites or optional probes. For example, let two jobs require respectively $\{a,b,x\}$ and $\{a,b,y\}$. Only the second common action emits an informative symbol, and only if the order was $a,b$. Both common actions look uninformative at the start, but performing them in order resolves the ambiguity. A static-response test would reject this feasible group. Likewise, pre-installing one decoder per realized history would carry the missing information through a second channel. A shared deployed program must include every branch, and its storage must be reported separately.
