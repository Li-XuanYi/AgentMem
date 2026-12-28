"""Bounded promotions, simultaneous hiding, and arbitrarily many required items."""
from itertools import product

from .mask import bits


def recover(n, k, b, s, ask, *, permission=None, drop_failed=False, shift=False):
    """Return exterior terms. Every query is (moved, cut, hidden).

    Default permission is s-1. Other settings and drop_failed / shift are
    stress tests, with no guarantee of complete recovery.
    """
    if not 0 < b < k < n or s < 1:
        raise ValueError("invalid parameters")
    c = k-b
    h = s-1 if permission is None else permission
    if h < 0:
        raise ValueError("negative permission")
    output, blocking = [], []

    def locate(hidden):
        moved, high = (), n-c
        while len(moved) < b:
            lo = 0
            while lo < high:
                mid = (lo+high)//2
                if ask(moved, c+len(moved)+mid, hidden):
                    high = mid
                else:
                    lo = mid+1
            if not high:
                return moved, True
            high -= 1
            moved += (c+high,)
        return moved, not high or ask(moved, k, hidden)

    for _ in range(s):
        tried = set()
        for choice in product(*blocking):
            hidden = tuple(sorted(set(choice)))
            if len(hidden) > h:
                continue
            if shift:
                hidden = tuple(c + (x-c+1) % (n-c) for x in hidden)
            if hidden in tried:
                continue
            tried.add(hidden)
            if ask((), n, hidden):
                p, success = locate(hidden)
                if not p:
                    return (0,)
                if success:
                    output.append(bits(p))
                if success or not drop_failed:
                    blocking.append(p)
                break
        else:
            break
    return tuple(output)
