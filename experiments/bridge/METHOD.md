# When should one task remember something only another task needs?

## Observation contract

A version runs T fair binary tool choices. Its terminal sign Y has unknown
conditional mean f(word). Jobs have independent residual noise conditional on
their words. Only outcomes, batch design and version labels survive. The
experimenter may choose couplings in advance. Private randomness, shared
randomness, decisions and trigger hits are unavailable to the decoder.
Individual word distributions stay fixed. Joint risks can change.

For a prefix h, write F_h(z) = f(hz) − mean_z f(hz) and
d(h) = (mean f(h1·) − mean f(h0·))/2. Centered suffix equality is precisely
the minimal layered state for emitting all future increments d(h) X,
X in {−1,1}. Equality implies common d and equal centered child functions.
Conversely summing increments along a suffix reconstructs F_h. All words
have positive mass. The output is a policy-relative decomposition of mean
return. It does not explain realized noise.

Self-pairs can learn this machine up to a global sign. Extend each discovered
class by both decisions. In paired runs use the same prefix coupling in two
regimes. Only at a specified pair of candidate states share the future in
one regime and give independent futures in the other. The difference of
expected products of terminal rewards divided by the known joint hit mass
is the inner product of the two centered suffixes. This uses pure classes
inductively, the correct coupling, and positive joint mass. Distances follow
by polarization. At a selected cell in each of two independent prefixes,
try a common or opposite decision, otherwise act independently. Half the
product difference is the product of the two mass-weighted d values. A
nonzero pivot gives every d up to reflection. Finite trials require a gap
assumption and may irreversibly merge classes. See relay.learn and feedback.Coupled.

Any collection of isolated pairs leaves simultaneous sign reflection
unobservable if both reflected response families are valid. The two means
and product determine the whole binary joint law, and the centered product
is unchanged. This applies adaptively to fresh pairs when the coupling is
chosen from past outcome batches. A cross-version pair can still store a
relation between unknown signs before a version retires.

## Force a new distinction in the surviving task

Allow two independent fair pair sources on a path L—B—R. There is no
three-party source. The three terminal outcomes must be observable together.
L and R are two fresh copies of a task with response μ + q U or μ + q V
at a port, with q nonzero and of unknown sign. U touches L and B only.
V touches B and R only. All other coins are independent. In B, feed
X = a_s U at time i and Y' = b_r V at a fixed later time j. Signs a,b
depend on the state before each choice. No access to U after i except
via the transition on X. B may refine its writer provided each refined
state projects back onto the original state and every transition and
local credit is preserved. No extra memory before i. Costs count extra
reachable states at each layer. Signs and topology are compiled offline.

The centered triple moment is

    q² E[UV f_B] = q² E[U b_r d_j(r)].

Condition on U,V to factor the leaves, then average the last contacted
decision over V. Each individual action still uses a fresh fair coin.
Choose the controller to make the right side positive in learned
coordinates. The observed sign then orients B and any connected retired
writer. It suffices to estimate the moment, without learning the leaf sign.
A zero response yields no such evidence. With zero triple moment the
whole binary triple law is unchanged by simultaneous reflection, since
all lower centered moments are invariant. This is a restricted experiment
class. One logged bit or a direct multi-party source changes the problem.

## Exact cost for adjacent contacts

For j = i+1 build a multigraph from the learned transitions. Each source
state s of mass p_s contributes an edge (u,v) from its two children.
Include loops. At the next layer let D_u = |d_j(u)|. Define

    H = Σ_s p_s (D_u + D_v)/2
    w_s = p_s min(D_u, D_v).

The best response with k spare states is H minus the least total weight
of monochromatic edges after deleting up to k vertices and two-coloring
the rest. Consequently the first k attaining H is exactly the minimum
odd cycle transversal on the positive-weight graph.

Proof. A copy of u offers an effective signed response c = ±D_u. For
fixed incoming destinations the best a_s gives p_s |c_v − c_u|/2.
Opposite colors attain the edge ceiling. Equal colors lose w_s. Two
copies offer both colors on every incident arrival independently, so
splitting deletes all incident penalties, including loops. Further
copies cannot help. Conversely any deletion and coloring constructs the
refined transition, both sign tables and projection. Randomizing between
the allowed deterministic plans cannot improve a linear expectation.
To reach H the remaining positive graph must be bipartite. QED.

Any finite simple graph without isolated vertices can arise by having
a fair header select edges, repeating edges to fill a power of two. Set
f(hxy)=D_{child(h,x)} y with distinct positive D at most one. Different
ordered edges yield distinct centered suffixes. The complexity of finding
the smallest lossless refinement thus includes ordinary
[odd cycle transversal](https://arxiv.org/abs/2409.00245).
The equivalence of vertex splitting and odd cycle transversal on simple
graphs is an existing result of [Gaikwad et al., Theorem 5.1 and
Corollary 5.3](https://arxiv.org/html/2510.26938v1#S5). The
[two-source topology](https://arxiv.org/abs/1112.4502) is also established.
The proposed result connects the protected writer to the
attainable credit signal and returns an executable policy for each budget.

In the extreme case f(xy)=αy the local writer discards x. Its loop forces
zero signal at width one. Retain x with one extra state and choose y=xV
with x=U. This gives signal α, while every local future credit is unchanged.
This example is also implementable with a one-bit register. Splitting has
a distinct cost model when the protected writer already has many states.
The two leaf responses must also stay aligned. If one flips sign, q² is
replaced by a negative product and the inferred orientation reverses.

## Nonadjacent contacts and free placement

Fix entry signs. Propagate possible U signs along the first arcs and
then through all ordinary choices. Mark states with a continuation to
a nonzero d_j. At every intermediate cut, including j, exactly the
marked states reached with both signs need an extra copy to achieve
E|d_j|. Indeed equality requires pointwise alignment on every useful
path. A merge of opposite signs allows a common continuation to the
same nonzero exit, where attaining equality is impossible. Conversely
remember U only at these mixed states. At pure states it is inferred,
and unmarked states have no useful descendants. This proves necessity
and sufficiency layer by layer for fixed entry signs. Enumerating
those signs gives the optimum peak width for full response.

If i,j may be freely chosen in the minimal machine, a nonzero signal
without extra memory exists exactly when f is nonadditive in its
individual decisions. An additive response gives singleton layers and
zero signal. Otherwise choose the last layer i at which some state has
two different children. Thereafter transitions ignore choices. The two
children must differ in some future d_j along their deterministic state
paths, or telescoping would make them equivalent. Set the exit signs
constant and orient each source to make its contribution nonnegative.
At least one is strictly positive. Conversely, if all transitions
ignore choices the single reachable state per layer makes f additive.
For an additive task with a nonzero effect after the first decision,
one extra copy at an adjacent cut suffices. A first-decision-only
response cannot serve as the center of this path.

These results cover fixed fair decisions, known layer boundaries and
strictly projected local credit. They leave general tool alphabets,
learning a useful intervention interface, unobserved confounding,
unbounded horizons and unrestricted memory recoding open.
