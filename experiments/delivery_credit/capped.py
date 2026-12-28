"""Exact one-bit probes for capped stable front moves. Positions start at one.

This module only works with sets and a noiseless containment oracle. A missing
required item can be represented by an index > n. None denotes unreachable.
The two tags have different meanings even when both are sorted tuples.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from math import comb

Items = tuple[int, ...]
Tag = Items | None
PrefixProbe = Callable[[Items, int], bool]  # front moves, then prefix length


def _threshold(lo: int, hi: int, test: Callable[[int], bool]) -> int:
    """Find the first true integer in [lo, hi], with hi known true or a sentinel."""
    while lo < hi:
        mid = (lo + hi) // 2
        if test(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class Caps:
    n: int
    k: int
    b: int

    def __post_init__(self) -> None:
        if not 0 < self.b < self.k < self.n:
            raise ValueError("expected 0 < b < k < n")

    @property
    def h(self) -> int:
        return self.k - self.b

    @property
    def tail(self) -> range:
        return range(self.h + 1, self.n + 1)

    def class_counts(self) -> tuple[int, int]:
        """Number of distinct top-k and capped-first response tables, respectively."""
        m, b = len(self.tail), self.b
        top = 1 + sum(comb(m, i) for i in range(b + 1))
        rank = sum(comb(self.n, i) for i in range(b + 2)) - comb(m, b + 1)
        return top, rank

    def tags(self, gold: Iterable[int]) -> tuple[Tag, Tag]:
        """Reference tags from known gold for synthetic checks, never used by recovery."""
        g = tuple(sorted(set(gold)))
        if not g or g[0] < 1:
            raise ValueError("expected a nonempty set of positive positions")
        x = tuple(i for i in g if i > self.h)
        if g[-1] > self.n or len(x) > self.b:
            return None, None
        return x, g[-(self.b + 1) :]

    def prefix(self, front: Items, length: int) -> Items:
        moved = set(front)
        if len(moved) != len(front) or len(front) > self.b or not 1 <= length <= self.n:
            raise ValueError("invalid action or prefix length")
        if not all(1 <= i <= self.n for i in front):
            raise ValueError("position outside candidate pool")
        rest = tuple(i for i in range(1, length + 1) if i not in moved)
        return (front + rest)[:length]

    def top_hit(self, top_tag: Tag, front: Items) -> bool:
        return top_tag is not None and set(top_tag).issubset(self.prefix(front, self.k))

    def first(self, rank_tag: Tag, front: Items) -> int | None:
        prefix = self.prefix(front, self.k)
        if rank_tag is None or not set(rank_tag).issubset(prefix):
            return None
        return 1 + max(prefix.index(i) for i in rank_tag)

    def _find_tail(self, ask: PrefixProbe) -> tuple[Items, bool]:
        """Return X, or the last b-set with a flag if impossibility is still possible."""
        last = tuple(range(self.n - self.b + 1, self.n + 1))
        for s in combinations(self.tail, self.b):
            if s == last:
                return s, True
            if not ask(s, self.k):
                continue
            other = next(i for i in self.tail if i not in s)
            needed = []
            for v in s:
                # If other < v, the lexicographically first swap already failed.
                if other < v or not ask(tuple(sorted((set(s) - {v}) | {other})), self.k):
                    needed.append(v)
            return tuple(needed), False
        raise AssertionError("a last b-set must exist")

    def recover_top(self, ask: PrefixProbe) -> Tag:
        """Ask only length k. An empty tuple means every action succeeds."""
        x, pending = self._find_tail(ask)
        return None if pending and not ask(x, self.k) else x

    def _complete(self, known: Items, hi: int, ask: PrefixProbe) -> Tag:
        """Ask whether [t] union the known suffix suffices, largest missing item first."""
        while len(known) <= self.b:
            r = _threshold(0, hi, lambda t: bool(t or known) and ask(known, len(known) + t))
            if r > self.h:  # sentinel for an unconfirmed tail
                return None
            if r == 0:
                break
            known = (r,) + known
            hi = r - 1
        return known

    def recover_rank(self, ask: PrefixProbe) -> Tag:
        """Use single-bit prefix probes with lengths 1 through k."""
        x, pending = self._find_tail(ask)
        return self._complete(x, self.h + int(pending), ask)

    def recover_long(self, ask: PrefixProbe, *, rank: bool) -> Tag:
        """Same moves and target tags, but offline probes may extend through n."""
        known: Items = ()
        hi = self.n + 1  # an unreachable pool is one extra binary-search outcome
        lo = 0 if rank else self.h
        while len(known) < self.b:
            r = _threshold(lo, hi, lambda t: bool(t or known) and ask(known, len(known) + t))
            if r > self.n:
                return None
            if r == lo:
                return known
            known = (r,) + known
            hi = r - 1
            if r <= self.h:  # rank mode: all remaining items lie in the common prefix
                return self._complete(known, hi, ask)
        if rank:
            return self._complete(known, self.h + int(hi > self.h), ask)
        return known if hi == self.h or ask(known, self.k) else None
