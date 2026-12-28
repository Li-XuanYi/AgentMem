"""D2 training-time binary feedback and decoding. See RECEIPT.md for the contract."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import comb
from operator import index

_Ask = Callable[[Sequence[int]], bool]


@dataclass
class _Judge:
    gold: frozenset[int]
    calls: int = 0
    positions: int = 0

    def __call__(self, prefix: Sequence[int]) -> bool:
        self.calls += 1
        self.positions += len(prefix)
        return self.gold.issubset(prefix)


def _recover(n: int, b: int, ask: _Ask) -> list[int]:
    if not ask(range(n)):
        return []
    tail = []
    for t in range(b + 1):
        # All as yet undiscovered evidence precedes the last item we moved.
        lo, hi = max(1, t), (t + tail[-1] if t else n)
        while lo < hi:
            mid = (lo + hi) // 2
            if ask(tail + list(range(mid - t))):
                hi = mid
            else:
                lo = mid + 1
        if lo == t:
            break
        tail.append(lo - t - 1)
    return tail


def _group(n: int, b: int, ask: _Ask, budget: int) -> tuple[bool, bool]:
    """Certify full labels and the action table via adaptive complement tests."""
    if not ask(range(n)):
        return False, True
    remaining = budget - 1
    positives = []
    unresolved = []

    def visit(lo: int, hi: int, required: bool) -> bool | None:
        """Is [lo, hi) nonempty in evidence? None means untested."""
        nonlocal remaining
        if not required:
            if not remaining:
                unresolved.append(hi - 1)
                return None
            remaining -= 1
            if ask([*range(lo), *range(hi, n)]):
                return False
        # Here the group contains evidence, even if no queries remain.
        if hi - lo == 1:
            positives.append(lo)
        elif not remaining:
            unresolved.append(hi - 1)
        else:
            mid = (lo + hi) // 2
            high = visit(mid, hi, False)
            visit(lo, mid, high is False)
        return True

    visit(0, n, True)
    if not unresolved:
        return True, True
    last_unknown = max(unresolved)
    return False, sum(p > last_unknown for p in positives) >= b + 1


def _pool_size(n: int) -> int:
    n = index(n)
    if not 0 <= n <= 50:
        raise ValueError("n must be between 0 and 50")
    return n


def observe(n: int, gold: Iterable[int], b: int = 2) -> tuple[list[int], dict[str, int]]:
    """Recover a descending tail via prefix bits. Only the tail is a training input."""
    n, b = _pool_size(n), index(b)
    labels = frozenset(map(index, gold))
    if not labels or any(i < -1 or i >= n for i in labels):
        raise ValueError("gold must contain pool indices or the outside sentinel -1")
    if not 0 <= b <= 2:
        raise ValueError("b must be 0, 1 or 2")

    judge = _Judge(labels)
    tail = _recover(n, b, judge)
    group = _Judge(labels)
    group_labels, group_actions = _group(n, b, group, judge.calls)

    # Evaluation only. Neither protocol is told the number of required items.
    reachable = bool(tail)
    k = len(labels) if reachable else 0
    classes = 1 + sum(comb(n, j) for j in range(1, b + 2))
    size_bits = n.bit_length()
    index_bits = (comb(n, k) - 1).bit_length()
    return tail, {
        "reachable": int(reachable),
        "calls": judge.calls,
        "positions": judge.positions,
        "fixed_bits": (classes - 1).bit_length(),
        "sparse_size_bits": size_bits,
        "sparse_index_bits": index_bits,
        "sparse_bits": size_bits + index_bits,
        "tail_exact": int(labels == frozenset(tail)),
        "tail_identified": int(reachable and (len(tail) <= b or tail[-1] == 0)),
        "group_calls": group.calls,
        "group_positions": group.positions,
        "group_labels": int(group_labels),
        "group_actions": int(group_actions),
    }


def finish(n: int, tail: Iterable[int], move: Iterable[int]) -> int:
    """Decode the first successful length (n+1 on failure). Use len(move) <= original b."""
    n = _pool_size(n)
    evidence, front = tuple(map(index, tail)), tuple(map(index, move))
    if any(i < 0 or i >= n for i in evidence + front):
        raise ValueError("indices must fall inside the pool")
    if len(evidence) > 3 or any(i <= j for i, j in zip(evidence, evidence[1:])):
        raise ValueError("tail must be strictly descending with at most three indices")
    if len(front) > 2 or len(set(front)) != len(front):
        raise ValueError("move must have at most two distinct indices")
    if not evidence:
        return n + 1
    for p in evidence:
        if p not in front:
            return p + 1 + sum(m > p for m in front)
    return 1 + max(front.index(p) for p in evidence)
