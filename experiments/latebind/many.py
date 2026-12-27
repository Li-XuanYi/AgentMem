"""Remove the bound on the number of broken rules. One isolated bad pilot remains."""

from itertools import count

from .credit import join, levels, tag


def bound(n, audit=False):
    if n < 1:
        raise ValueError("empty registry")
    if audit:
        return n+(3*n).bit_length()
    t = 0
    while (1 << t) < n+t+1:
        t += 1
    return n+t


def layout(n):
    """Assign each arriving rule the next non-power-of-two address."""
    if n < 1:
        raise ValueError("empty registry")
    addresses = []
    for j in count(3):
        if j & (j-1):
            addresses.append(j)
        if len(addresses) == n:
            return addresses


def multi_tag(i, trial, audit=False):
    if trial not in (1, 2, 3):
        raise ValueError("invalid trial")
    if not audit:
        j = bound(i)
        low = j & -j
        return 1 << ((j, low, j-low)[trial-1]-1)
    # Interleave parity bits. Appending a rule never renumbers earlier slots.
    _, _, u, v, phase = tag(i, trial, True)
    return 1 << (i-1), (join(u, v) << 2) | phase


def size_many(n, audit=False):
    return n+2*levels(n)+2 if audit else bound(n)


def stream(n, observations, audit=False, prior=b""):
    """Store orientations or add late failures. n is public for this batch."""
    width = size_many(n, audit)
    length = (width+7)//8
    if prior and len(prior) != length:
        raise ValueError("message length")
    acc = int.from_bytes(prior, "big")
    for i, trial, bit in observations:
        if not 1 <= i <= n or bit not in (0, 1):
            raise ValueError("invalid observation")
        if not bit:
            continue
        effect = multi_tag(i, trial, audit)
        if audit:
            effect = effect[0] | (effect[1] << n)
        acc ^= effect
    return acc.to_bytes(length, "big")


def recover(n, packed, audit=False):
    acc = int.from_bytes(packed, "big")
    if acc >= 1 << size_many(n, audit):
        raise ValueError("invalid padding")
    if audit:
        policy = acc & ((1 << n)-1)
        signature = acc >> n
        anomaly = None
        if signature:
            for i in range(1, n+1):
                trial = signature & 3
                if trial and multi_tag(i, trial, True)[1] == signature:
                    anomaly = i, trial
                    policy ^= 1 << (i-1)
                    break
            else:
                raise ValueError("unknown exception")
        return tuple(i for i in range(1, n+1) if policy & (1 << (i-1))), anomaly
    bad = 0
    for j in range(1, acc.bit_length()+1):
        if acc & (1 << (j-1)):
            bad ^= j
    if bad > bound(n):
        raise ValueError("unknown exception")
    if bad:
        acc ^= 1 << (bad-1)
    broken = []
    for i, j in reversed(list(enumerate(layout(n), 1))):
        if acc & (1 << (j-1)):
            broken.append(i)
            for t in (1, 2, 3):
                acc ^= multi_tag(i, t)
    if acc:
        raise ValueError("residual")
    return tuple(reversed(broken)), None
