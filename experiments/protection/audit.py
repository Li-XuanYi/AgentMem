"""Try actual and hypothetical merges against the emitted check."""

import json
from itertools import permutations

if __package__:
    from .compile_checks import SLOTS, advance, compile_checker, truth, words
else:
    from compile_checks import SLOTS, advance, compile_checker, truth, words


def exact(perm):
    return {x: truth(x, perm) for t in (1, 2, 3) for x in words(t)}


def extra_state(path):
    """A stationary five-state simulator indistinguishable up to length three."""
    role = 0
    for event in path:
        if role == 1 and event == 2:
            role = 4  # Replaces 0. Retain its current and one-step outputs.
        elif role == 4:
            role = event ^ 1
        else:
            role = advance(role, event)
    return 1 if role in (0, 1, 4) else -1


def audit():
    compatible = refused = checked = rejected = false_alarm = 0
    for perm in permutations(SLOTS):
        # The start row is part of the generator, not a learned action.
        checker = compile_checker(exact(perm))
        if checker is None:
            refused += 1
            continue
        compatible += 1
        for path in words(4):
            assert checker.read(path) == truth(path, perm)
        for state in (None, *SLOTS):
            for event in SLOTS:
                ref = checker.protect(state, 1 << event, 0)
                keep, why = checker.review(state, 1 << event, 0, ref)
                false_alarm += (why is not None or keep != ref)
                # Same current answer, opposite future-test bit.
                wrong = ref ^ 2
                keep, why = checker.review(state, 1 << event, 0, wrong)
                checked += 1
                rejected += (keep == ref and why == (checker.challenge,))
    return {"accepted_permutations": compatible, "refused_permutations": refused,
            "wrong_same_action": checked, "rejected": rejected, "false_alarms": false_alarm,
            "hidden_state_disagreements": {
                t: sum(extra_state(x) != truth(x) for x in words(t))
                for t in range(1, 5)}}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
