"""Exhaust an abstract alphabet, including every length of intervening trace."""
from collections import Counter, deque

from experiments.errands.progress import Program, decode_stages

from .plans import covers, finish, guarantees, indices, select, subsequences
from .run import OUT, save
from .storage import COLORS, KINDS, SHAPES, alphabet, audit, machine


def patterns(length, prefix=()):
    """Restricted growth up to independent color renaming within each type."""
    if len(prefix) == length:
        yield prefix
        return
    for k in KINDS[:len({t for t, c in prefix})+1]:
        used = {c for t, c in prefix if t == k and c is not None}
        for c in COLORS[:len(used)+2]:
            yield from patterns(length, prefix + ((k, c),))


def counterexample(task, pending, seq):
    # Product of ordered visits and the original task. A single frame
    # can complete several visits. A cycle need only be checked once.
    todo = deque([(pending, 0, ())])
    seen = set()
    symbols = alphabet(task)
    while todo:
        p, pos, word = todo.popleft()
        if not p or (p, pos) in seen:
            continue
        if pos == len(seq):
            return word
        seen.add((p, pos))
        for mask in symbols:
            j = pos
            while j < len(seq) and (1 << seq[j]) & mask:
                j += 1
            todo.append((task.advance(p, mask), j, word+(mask,)))
    return None


def verify(task):
    inputs, outputs, _, _ = machine(task, "ledger")
    assert set(inputs) == {task.matches(k, c) for k in KINDS for c in COLORS[1:]} | {0}
    counts = Counter(tasks=1, live=len(outputs))
    for state in outputs:
        accepted = []
        for seq in subsequences(indices(state)):
            masks = [guarantees(task)[i] for i in seq]
            good = finish(task, state, seq) == 0
            assert good == covers(task, state, masks)
            assert good == (counterexample(task, state, seq) is None)
            if good:
                accepted.append(seq)
            counts.update(words=1, certified=int(good))
        assert accepted[0] == select(task, state, "promise")
        for mode in ("same", "adjacent", "unsafe"):
            result = select(task, state, mode)
            if result not in accepted:
                assert mode == "unsafe"
                counts["unsafe_rejected"] += 1
    a, b = audit(task, "ledger"), audit(task, "promise")
    counts.update(smaller=int(b["states"] < a["states"]),
                  larger=int(b["states"] > a["states"]),
                  bit_save=int(b["qbits"] < a["qbits"]),
                  bit_extra=int(b["qbits"] > a["qbits"]),
                  tight_both=int(all(r["lower"] == r["states"] for r in (a, b))))
    return counts


def main():
    assert __debug__
    result = {}
    for widths in SHAPES:
        counts = Counter()
        for targets in patterns(sum(widths)):
            counts.update(verify(Program(decode_stages(widths), targets)))
        result["+".join(map(str, widths))] = counts
        print(widths, counts, flush=True)
    save(OUT / "abstract.json", result, 2)


if __name__ == "__main__":
    main()
