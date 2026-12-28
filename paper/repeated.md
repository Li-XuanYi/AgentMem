# The cost of handing off more than once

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
