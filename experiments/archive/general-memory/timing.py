"""Causal read timing. The service learns a schedule after the root memory is sealed."""
import json
from fractions import Fraction
from itertools import product
from availability import coefficients, step


def offer(h, k, pattern, messages):
    # Service side, not available to the memory writer.
    hits = [i for i in range(h) if pattern & (1 << (h - 1 - i))]
    if len(hits) < k:
        raise ValueError("outside service envelope")
    width = (h - k + messages) // messages
    return hits[-k] // width, sum(1 << (h - 1 - t) for t in hits[-k:])


def session(data, u, state, target, pattern, h, k, messages, signal, certified):
    # With an untrusted signal the hard-correctness policy cannot skip early hits.
    start = signal * ((h - k + messages) // messages) if certified else 0
    history = []
    for t in range(h):
        half = 1 << (h - 1 - t)
        flag = bool(pattern & half)
        side = int(bool(target & half))

        def read():
            assert flag and half not in history
            history.append(half)
            index = ((target // half) ^ 1) * half
            return data[index:index + half]

        state, u = step(state, u, half, side, flag and t >= start, read)
    return state.get(0), sum(history), len(history)


def enumerate_bounds():
    cases = 0
    rows = []
    for h in range(1, 11):
        for k in range(1, h + 1):
            for messages in range(1, h - k + 2):
                width = (h - k + messages) // messages
                worst = Fraction(0)
                for s in range(1 << h):
                    if s.bit_count() < k:
                        continue
                    signal, opt = offer(h, k, s, messages)
                    first = [i for i in reversed(range(h - signal * width)) if s & (1 << i)][:k]
                    assert len(first) == k
                    cost = sum(1 << i for i in first)
                    worst = max(worst, Fraction(cost, opt))
                    cases += 1
                assert 2**(width - 1) <= worst < 2**width
                if messages >= h - k + 1:
                    assert worst == 1
                if (h, k) == (8, 4):
                    rows.append({"messages": messages, "bits": (messages - 1).bit_length(),
                                 "worst_ratio": str(worst)})
    return {"bound_tests": cases, "h8_k4": rows}


def replay_sessions(h, k, all_targets):
    u = frozenset(i for i in range(1 << h) if i.bit_count() >= k)
    data = tuple(int.from_bytes(f"Prior meeting note {i:03}".encode().ljust(32), "big")
                 for i in range(1 << h))
    state = coefficients(data, u)
    runs = 0
    full = (1 << h) - 1
    numbers = {}
    for s in sorted(u):
        addresses = range(1 << h) if all_targets else [s, full ^ s]
        for messages, target in product([1, 2, h - k + 1], addresses):
            signal, opt = offer(h, k, s, messages)
            for certified in (False, True):
                got, traffic, calls = session(data, u, state, target, s, h, k,
                                              messages, signal, certified)
                assert calls == k and got == data[target]
                assert traffic >= opt
                if certified and messages >= h - k + 1:
                    assert traffic == opt
                if s == full:
                    numbers[str(messages) if certified else "untrusted"] = traffic
                runs += 1
    # A dishonest all-up forecast on an early-only schedule is not a certificate.
    short = ((1 << k) - 1) << (h - k)
    count = h - k + 1
    inflated, _ = offer(h, k, full, count)
    for certified in (False, True):
        got, _, _ = session(data, u, state, 0, short, h, k, count, inflated, certified)
        assert got == (None if certified else data[0])
    return {"h": h, "k": k, "payload_words": len(state), "coverage_masks": len(u),
            "targets_per_mask": (1 << h) if all_targets else 2, "trials": runs,
            "all_available_read_words": numbers, "broken_contract_detected": True}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    print(json.dumps({"timing": enumerate_bounds(),
                      "text": [replay_sessions(5, 3, True), replay_sessions(8, 4, False)]},
                     indent=2))
