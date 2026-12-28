"""A stateless, byte-to-byte policy for POPGym ConcentrationHard.

Every call processes ONE new observation. No timer, board, action stack, rank
table, or other episode state lives outside the returned bytes. The protocol
uses the reward and the visibility of the saved address to identify the phase.
"""
from functools import lru_cache
from math import perm
from typing import NamedTuple


SIZE = 52
DOWN = 13
ALL = tuple(range(DOWN))
MODES = ("offset", "identity", "implicit", "matched", "window", "fixed")


class Layout(NamedTuple):
    normal: int
    pending: int
    states: int


def words(d, n, repeat=False):
    return d**n if repeat else perm(d, n)


def volume(d, k, repeat=False):
    return sum(words(d, n, repeat) for n in range(k+1))


def rank(word, alphabet, repeat=False):
    """Enumerate words by length, then lexical order."""
    pool = list(alphabet)
    local = 0
    for item in word:
        i = pool.index(item)
        local = local*len(pool) + i
        if not repeat:
            pool.pop(i)
    return volume(len(alphabet), len(word)-1, repeat) + local


def unrank(index, alphabet, repeat=False):
    d = len(alphabet)
    if index < 0:
        raise ValueError(index)
    size = 0
    while index >= (count := words(d, size, repeat)):
        if not count:
            raise ValueError("word outside alphabet")
        index -= count
        size += 1
    pool = list(alphabet)
    result = []
    for i in range(size):
        block = words(d if repeat else d-i-1, size-i-1, repeat)
        j, index = divmod(index, block)
        result.append(pool[j])
        if not repeat:
            pool.pop(j)
    return tuple(result)


def spans(d, k, limit):
    # Distance is 2..n+1 for an intact payload of length n. At the
    # truncation boundary the mate could be farther away than the payload.
    for n in range(1, limit+1):
        places = min(k, d-1) if n == limit else n
        yield n, places, perm(d-1, n)*places


@lru_cache(None)
def layout(mode, width, d):
    """Public combinatorics only. No trajectory information is cached."""
    if mode not in MODES or width not in (3, 4, 5) or not 1 <= d <= DOWN:
        raise ValueError((mode, width, d))
    if mode == "fixed":
        d = DOWN
    if mode == "matched":
        out = layout("offset", width, d)
        return Layout(out.normal, out.pending, volume(d, out.normal))
    budget = (1 << (8*width)) // SIZE
    for k in range(d, 0, -1):
        regular = volume(d, k, mode == "window")
        if regular > budget:
            continue
        if d == 1 or mode not in ("offset", "identity"):
            return Layout(k, k, regular)
        for limit in range(min(d-1, k), 0, -1):
            if mode == "offset":
                used = regular + sum(size for _, _, size in spans(d, k, limit))
            else:
                # A hidden anchor at zero reward uniquely identifies a
                # pending payment. Identity and payload are distinct.
                used = max(regular, volume(d, limit+1)-1-d)
            if used <= budget:
                return Layout(k, limit, used)
    raise ValueError("insufficient capacity")


def pack_pair(word, distance, alphabet, y, spec):
    reduced = tuple(i for i in alphabet if i != y)
    d, k, limit = len(alphabet), spec.normal, spec.pending
    offset = volume(d, k)
    for n, places, block in spans(d, k, limit):
        if n == len(word) and 2 <= distance <= places+1:
            local = rank(word, reduced) - volume(d-1, n-1)
            return offset + local*places + distance-2
        offset += block
    raise ValueError("invalid pending pair")


def unpack_pair(index, alphabet, y, spec):
    reduced = tuple(i for i in alphabet if i != y)
    d, k, limit = len(alphabet), spec.normal, spec.pending
    index -= volume(d, k)
    if index < 0:
        raise ValueError(index)
    for n, places, block in spans(d, k, limit):
        if index < block:
            local, j = divmod(index, places)
            return unrank(local + volume(d-1, n-1), reduced), j+2
        index -= block
    raise ValueError("invalid pair index")


def walk(board, start, step, count=1):
    """Walk over currently hidden positions in cyclic order."""
    for delta in range(1, SIZE+1):
        pos = (start+step*delta) % SIZE
        if board[pos] == DOWN:
            count -= 1
            if count == 0:
                return pos
    raise ValueError("not enough uncollected positions")


def act(mode, width, memory, board, reward):
    """Return (next action, memory bytes, diagnostic); ignore terminal calls."""
    if reward is None:
        if memory is not None or any(x != DOWN for x in board):
            raise ValueError("invalid reset")
        return 0, bytes(width), "scan"
    if len(memory) != width:
        raise ValueError("invalid state width")
    code, anchor = divmod(int.from_bytes(memory, "little"), SIZE)
    seen = [0]*DOWN
    for x in board:
        if x != DOWN:
            seen[x] += 1
    y = board[anchor]
    # On success the former alphabet includes the rank just collected.
    active = tuple(i for i, n in enumerate(seen) if n < 4 or (reward > 0 and i == y))
    alphabet = ALL if mode == "fixed" else active
    spec = layout(mode, width, len(alphabet))
    repeat = mode == "window"

    def issue(action, address, token, event, table=spec):
        if not 0 <= token < table.states or not 0 <= address < SIZE:
            raise ValueError((mode, token, table))
        return action, (token*SIZE+address).to_bytes(width, "little"), event

    def scan(word):
        after = ALL if mode == "fixed" else tuple(i for i, n in enumerate(seen) if n < 4)
        table = layout(mode, width, len(after))
        pos = walk(board, anchor, 1)
        return issue(pos, pos, rank(word[-table.normal:], after, repeat), "scan", table)

    if reward == 0:
        if y == DOWN:
            # The older mate was issued immediately. The address is the
            # newer of the two, which is still down. No offset is needed.
            if mode == "identity":
                name, *tail = unrank(code+len(alphabet)+1, alphabet)
                if seen[name] % 2 != 1:
                    raise ValueError("stored identity contradicted")
                code = rank(tail, alphabet)
            return issue(anchor, anchor, code, "cash")
        if mode == "offset" and code >= volume(len(alphabet), spec.normal):
            word, distance = unpack_pair(code, alphabet, y, spec)
            old = walk(board, anchor, -1, distance)
            return issue(old, anchor, rank(word, alphabet), "cash")
        word = unrank(code, alphabet, repeat)
        if y in word:
            old = walk(board, anchor, -1, len(word)-word.index(y))
            remaining = tuple(x for x in word if x != y)
            return issue(old, anchor, rank(remaining, alphabet, repeat), "known")
        other = walk(board, anchor, 1)
        return issue(other, other, code, "probe")

    word = unrank(code, alphabet, repeat)
    if reward > 0:
        return scan(word)
    # On failure x and y have odd multiplicity. Their two positions
    # are temporarily visible, so skipping all visible cards finds the
    # exact old suffix, even if an earlier success left holes in it.
    x, = (i for i, n in enumerate(seen) if n % 2 and i != y)
    if y not in word:
        # In scan order x immediately preceded y. On a wrap there
        # are at least two other hidden cards (one mate of x and of y).
        return scan(word+(x, y))
    distance = len(word)+1-word.index(y)
    tail = (tuple(i for i in word if i != y)+(x,))[-spec.pending:]
    if mode == "offset":
        token = pack_pair(tail, distance, alphabet, y, spec)
        return issue(anchor, anchor, token, "commit")
    old = walk(board, anchor, -1, distance-1)
    if mode == "identity":
        token = rank((y,)+tail, alphabet)-len(alphabet)-1
    else:
        token = rank(tail, alphabet, repeat)
    return issue(old, anchor, token, "commit")
