"""Exact handoff compatibility for sets of obligatory actions with static replies."""
from functools import lru_cache
from itertools import combinations


def indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


class Oracle:
    """Row numbers are compilation inputs. Nothing here runs in the worker."""

    def __init__(self, rows, scripts=None):
        self.rows = rows
        self.scripts = scripts
        self.keys = sorted(set().union(*rows))
        self.domains = {}
        self.answers = {}
        self.same = []
        labels = {}
        for i, row in enumerate(rows):
            key = frozenset(row)
            labels[key] = labels.get(key, 0) | (1 << i)
        for row in rows:
            self.same.append(labels[frozenset(row)])
        for a in self.keys:
            replies = {}
            for i, row in enumerate(rows):
                if a in row:
                    replies[row[a]] = replies.get(row[a], 0) | (1 << i)
            self.domains[a] = sum(replies.values())
            self.answers[a] = tuple(sorted(replies.items()))
        self.conflicts = [0] * len(rows)
        if scripts is not None:
            for i, j in combinations(range(len(rows)), 2):
                for a, b in zip(scripts[i], scripts[j], strict=True):
                    if a != b:
                        self.conflicts[i] |= 1 << j
                        self.conflicts[j] |= 1 << i
                        break
                    if rows[i][a] != rows[j][b]:
                        break
        self.failure = lru_cache(maxsize=120000)(self._failure)

    def split(self, mask):
        first = (mask & -mask).bit_length() - 1
        if not mask or not mask & ~self.same[first]:
            return None, ()
        for a in self.keys:
            if mask & ~self.domains[a]:
                continue
            for _, subset in self.answers[a]:
                part = mask & subset
                if part:
                    if part != mask:
                        return a, tuple((v, m & mask) for v, m in self.answers[a] if m & mask)
                    break
        return None, None

    def _failure(self, mask):
        """Return one blocked subset, or zero if there is a policy."""
        _, groups = self.split(mask)
        if groups is None:
            return mask
        for _, child in groups:
            failure = self.failure(child)
            if failure:
                return failure
        return 0

    def possible(self, mask, kind="adaptive"):
        if not mask:
            return True
        if kind == "adaptive":
            return not self.failure(mask)
        if kind == "fixed":
            if self.scripts is None:
                raise ValueError("fixed paths required")
            return not any(mask & self.conflicts[i] for i in indices(mask))
        if kind == "silent":
            return not mask & ~self.same[next(indices(mask))]
        if kind == "next":
            return any(not mask & ~d for d in self.domains.values())
        raise ValueError(kind)

    def tree(self, mask, kind="adaptive", used=()):
        """Build a response tree. None marks completion, not a decoder action."""
        if not self.possible(mask, kind) or not mask:
            raise ValueError("undecodable message")
        i = next(indices(mask))
        if len(used) == len(self.rows[i]):
            return None
        if kind == "fixed":
            a = self.scripts[i][len(used)]
        elif kind in ("adaptive", "silent"):
            a, _ = self.split(mask)
            if a is None:
                # Ignore all further symbols in a leaf.
                end = None
                for b in reversed(sorted(set(self.rows[i]) - set(used))):
                    end = b, {None: end}
                return end
        else:
            raise ValueError(kind)
        assert a not in used and not mask & ~self.domains[a]
        return a, {v: self.tree(mask & part, kind, used + (a,))
                   for v, part in self.answers[a] if mask & part}


def obstruction(oracle, blocks):
    """Project a stuck branch onto whole histories, retaining every row of each."""
    failed = oracle.failure(sum(blocks))
    keep = [i for i, block in enumerate(blocks) if block & failed]
    if not keep:
        return ()
    for i in tuple(keep):
        if oracle.failure(sum(blocks[j] for j in keep if j != i)):
            keep.remove(i)
    return tuple(keep)
