# Reusing a pending score to store new decision evidence

See [the contract and derivation](METHOD.md) and the two modules
[promises](../../src/agentmem/promises.py) and [settle](../../src/agentmem/settle.py).
All of these tests use the standard library.

```sh
python -m pip install -e .
python experiments/settle/dispatch.py
python experiments/settle/check.py
python experiments/settle/convex.py
python -m unittest discover -s tests -p test_settle.py -v
```

The dispatch evaluator executes 128 SQLite cases, six binary tools and
two final dispatch choices. Half the difference of the signed outcomes
is the due credit. The compiler receives the complete contrast table,
including ties. It has no environment labels. The evaluation uses the
same finite world. It tests representation and execution, with no
held-out inference or claim of statistical efficiency. With 32 possible
initial scores the learned class counts are 1, 2, 3, 3, 4, 3, 3.
The exact width is 42. A direct product preserving the original score
exactly would use 128 states at peak. These solve different contracts.

All 64 words were checked from every initial slot over reachable endpoints.
On 32,768 simulated jobs using the same word and random draws across
the two layouts, the local layout and the endpoint layout both gave
87.88% dispatch success. Always using the first bin gave 57.98%.
The exact optimum from the table is 56/64. Scores are uniformly spaced
from −1 to 1. Local interleaving reduced old mean squared displacement
from .65336 to .01747, with simulated mean change .000018. This is a
comparison with one feasible layout. Setting the two final choices to
have identical outcomes collapses all layers to a single class and
retains every starting score exactly.

The independent interval oracle checks all nine expiration schedules up
to three tasks. The planar verifier checks all 511 nonempty subsets of a
three-by-three grid and four explicit sets, including convex and collinear
instances. The unit tests also cover every binary three-step final response
table and a 65,536-step rolling stream with seven live labels and 32
starting scores. Its private alphabet is 2,377,986 slots, or 22 bits
per stream, excluding shared clock and code. The schedule formula is used
directly. General Pareto enumeration is restricted to very small layers.
