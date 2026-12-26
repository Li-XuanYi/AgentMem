"""Trace a critical read and compare service policies at the same write capacity."""
from fractions import Fraction
from itertools import product
import json
from availability import coefficients, replay, families


def run():
    rules = {"last": frozenset([1, 3, 5, 7]), "two": frozenset([3, 5, 6, 7])}
    x = (0,) * 8
    y = (1, 0) * 4
    u = rules["two"]
    state = coefficients(x, u)
    assert state == coefficients(y, u)
    assert x[1] == y[1] and x[0] != y[0]
    for data in (x, y):
        assert replay(data, state, u, 0, 5, 3) == (data[0], 2)
        # After two missed windows, no suffix can meet the two-window contract.
        assert replay(data, state, u, 0, 1, 3) == (None, 0)
    scores = {}
    for numerator, shared in [(1, False), (4, False), (4, True)]:
        p = Fraction(numerator, 5)
        def prob(s):
            if shared:
                return p if s == 7 else 1 - p if s == 0 else 0
            return p**s.bit_count() * (1 - p)**(3 - s.bit_count())
        scores[f"p={float(p)} shared={shared}"] = [
            float(sum(prob(s) for s in u)) for u in rules.values()]
    scenarios = 0
    for name in ("meeting agenda", "experiment note"):
        docs = [(f"{name} for unit {i}, frozen version {i+3}.").encode().ljust(64)
                for i in range(8)]
        data = tuple(int.from_bytes(raw, "big") for raw in docs)
        for family in families(3):
            written = coefficients(data, family)
            # Round-trip fixed-width payload with public plan and sort order.
            stored = b"".join(written[t].to_bytes(64, "big") for t in sorted(family))
            assert len(stored) == 64 * len(family)
            rebuilt = {t: int.from_bytes(stored[i*64:(i+1)*64], "big")
                       for i, t in enumerate(sorted(family))}
            for target, s in product(range(8), repeat=2):
                got, calls = replay(data, rebuilt, family, target, s, 3)
                if s in family:
                    assert got.to_bytes(64, "big") == docs[target]
                else:
                    assert got is None
                scenarios += 1
    return dict(critical_read_witness=True, ordered_policies=list(rules),
                coverage=scores, text_scenarios=scenarios)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    print(json.dumps(run(), indent=2))
