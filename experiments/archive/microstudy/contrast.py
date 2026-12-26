"""Constructed event-set counterexamples. No task, language model, or benchmark."""
from fractions import Fraction
from itertools import permutations


def classify(old, new, observed):
    def differences(left, right):
        events = set.intersection(*(a - b for a, b in zip(left, right, strict=True)))
        assert events == set.intersection(*left) - set.union(*right)
        return events

    a, b = differences(old, new), differences(new, old)
    visible = observed & (a | b)
    if not a or not b:
        return "review"
    return "old" if visible == a else "new" if visible == b else "review"


def score(references, observed):
    return sum(Fraction(len(s & observed), len(s | observed)) for s in references) / len(references)


def compare(label, old, new, observed, expected):
    proposed = classify(old, new, observed)
    assert all(classify(old, order, observed) == proposed for order in permutations(new))
    a, b = score(old, observed), score(new, observed)
    nearest = "old" if a > b else "new" if a < b else "review"
    assert (proposed, nearest) == expected
    print(f"{label}: consensus={proposed}, mean-Jaccard={nearest} ({a} vs {b})")


if __name__ == "__main__":
    # Current implementation is legacy in both cases, by construction.
    compare("helper overlap",
            [{"legacy"}, {"legacy"}],
            [{"current", "u", "v"}, {"current", "w", "z"}],
            {"legacy", "u", "v", "w", "z"}, ("old", "new"))
    # Either implementation may use several wrappers. Only the audit helper is
    # common across the historical edits. It is not part of the route contract.
    compare("audit drift",
            [{"log0", "old1", "old2"}, {"log0", "old3", "old4"}],
            [{"log1", "new1", "new2"}, {"log1", "new3", "new4"}],
            {"log1", "old1", "old2", "old3", "old4"}, ("new", "old"))
