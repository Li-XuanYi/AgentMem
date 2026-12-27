"""Common-overwrite tests. A one means only whole-plan success."""

from itertools import combinations, product


def exposure(plans, wins):
    """Find a passing background that exposes each harmful one-site edit.

    The returned witness is itself an executable repair of both contestants:
    overwrite all coordinates except the focal one with these donor values.
    """
    choices = [sorted(set(t)) for t in zip(*plans)]
    if set(product(*choices)) != set(plans):
        raise ValueError("the legal action domain must be Cartesian")
    cover = {}
    for donor in plans:
        if not wins[donor]:
            continue
        detects = set()
        for i, options in enumerate(choices):
            for alt in options:
                mutant = donor[:i]+(alt,)+donor[i+1:]
                if not wins[mutant]:
                    detects.add((i, donor[i], alt))
        if detects:
            cover[donor] = detects
    needed = set().union(*cover.values())
    for size in range(len(cover)+1):
        for group in combinations(cover, size):
            if set().union(*(cover[d] for d in group)) == needed:
                return {tag: next(donor for donor in group if tag in cover[donor])
                        for tag in sorted(needed)}
    raise AssertionError("unreachable")


def replay(old, new, tests):
    for i, (a, b) in enumerate(zip(old, new)):
        if (i, a, b) in tests:
            donor = tests[i, a, b]
            yield (i, donor, donor[:i]+(b,)+donor[i+1:])


def exhaustive_loss(old, new, wins):
    """Slow verifier. -1 means leave this site as each plan chose it."""
    options = [sorted(set(xs)) + [-1] for xs in zip(*wins)]
    for patch in product(*options):
        a, b = [tuple(y if y != -1 else x for x, y in zip(plan, patch))
                for plan in (old, new)]
        if wins[a] and not wins[b]:
            return True
    return False


def credit(tests, i, old):
    """Binary proposals. Refuse to trade one successful repair for another."""
    if (i, old, 1-old) in tests:
        return old
    if (i, 1-old, old) in tests:
        return 1-old
    return None  # No distinguishable effect. Do not manufacture a label.
