"""Defer one known pair only when all subsequent forced exits fit the budget."""
from functools import lru_cache
from math import comb, perm
from typing import NamedTuple

from .policy import DOWN, SIZE, layout, rank, unrank, volume, walk


MODES = ("defer", "always", "extra", "immediate")


class Space(NamedTuple):
    length: int
    singles: int
    duplicates: int
    exits: int

    @property
    def total(self):
        return self.singles+self.duplicates+self.exits


@lru_cache(None)
def space(width, d, m):
    k = layout("implicit", width, d).normal
    repeated = sum(comb(n, 2)*perm(d, n-1) for n in range(2, m+1))
    exits = sum((n-1)*perm(d, n) for n in (m-1, m) if n >= 2)
    return Space(k, volume(d, k), repeated, exits)


@lru_cache(None)
def limit(width):
    max_k = layout("implicit", width, DOWN).normal
    return max(m for m in range(2, max_k+1)
               if all(SIZE*space(width, d, m).total <= 256**width for d in range(1, DOWN+1)))


def duplicate(word):
    for j, x in enumerate(word):
        i = word.index(x)
        if i != j:
            return i, j
    return None


def encode(word, alphabet, m, table, distance=0):
    d, n = len(alphabet), len(word)
    if distance:
        if n not in (m-1, m) or not 2 <= distance <= n:
            raise ValueError((n, distance))
        first = table.singles + table.duplicates
        if n == m:
            first += (m-2)*perm(d, m-1)
        return first + (rank(word, alphabet)-volume(d, n-1))*(n-1)+distance-2
    pair = duplicate(word)
    if not pair:
        return rank(word, alphabet)
    if n > m:
        raise ValueError("cannot fund a later exit")
    i, j = pair
    reduced = word[:j]+word[j+1:]
    first = table.singles + sum(comb(z, 2)*perm(d, z-1) for z in range(2, n))
    return first + (comb(j, 2)+i)*perm(d, n-1) + rank(reduced, alphabet)-volume(d, n-2)


def decode(code, alphabet, m, table):
    d = len(alphabet)
    if m == 0 or code < table.singles:
        return unrank(code, alphabet), 0
    code -= table.singles
    for n in range(2, m+1):
        count = perm(d, n-1)
        if code < comb(n, 2)*count:
            slot, idx = divmod(code, count)
            j = next(j for j in range(1, n) if comb(j+1, 2) > slot)
            i = slot-comb(j, 2)
            reduced = unrank(volume(d, n-2)+idx, alphabet)
            return reduced[:j]+(reduced[i],)+reduced[j:], 0
        code -= comb(n, 2)*count
    for n in (m-1, m):
        if code < (n-1)*perm(d, n):
            idx, delta = divmod(code, n-1)
            return unrank(volume(d, n-1)+idx, alphabet), delta+2
        code -= (n-1)*perm(d, n)
    raise ValueError("unknown control state")


def act(mode, width, memory, board, reward, *, intervene=False):
    """Read one public observation. Only the diagnostic replay sets intervene."""
    if mode not in MODES:
        raise ValueError(mode)
    if reward is None:
        if memory is not None or any(x != DOWN for x in board):
            raise ValueError("invalid reset")
        return 0, bytes(width), "scan"
    if len(memory) != width:
        raise ValueError("wrong width")
    m = limit(width) if mode in ("defer", "always") else 0
    count = [0]*DOWN
    for x in board:
        if x != DOWN:
            count[x] += 1
    code, anchor = divmod(int.from_bytes(memory, "little"), SIZE)
    y = board[anchor]
    # A visible anchor identifies a just-retired rank. Old-pair exits
    # with a hidden anchor were already encoded on the reduced alphabet.
    alphabet = tuple(i for i, v in enumerate(count) if v < 4 or (reward > 0 and i == y))
    table = space(width, len(alphabet), m)
    word, distance = decode(code, alphabet, m, table)

    def send(action, address, tail, event, jump=0, letters=alphabet):
        box = space(width, len(letters), m)
        if duplicate(tail) is None and len(tail) > box.length:
            if mode == "extra":
                trial = tail[-box.length-1:]
                if rank(trial, letters)*SIZE+SIZE <= 256**width:
                    tail = trial
                else:
                    tail = tail[-box.length:]
            else:
                tail = tail[-box.length:]
        token = encode(tail, letters, m, box, jump)
        if not 0 <= token < (256**width//SIZE if mode == "extra" else box.total):
            raise ValueError("overflow")
        return action, (token*SIZE+address).to_bytes(width, "little"), event

    if reward == 0:
        if y == DOWN:
            if not distance:
                return send(anchor, anchor, word, "cash")
            # The cursor is not an endpoint. On completion it stays
            # face down, so the next observation cannot identify a retired
            # rank. Encode with the future alphabet before the second flip.
            odd, = (i for i in alphabet if count[i] % 2)
            after = tuple(i for i in alphabet if i != odd or count[odd] != 3)
            return send(walk(board, anchor, -1, distance), anchor, word,
                        "cash_old", letters=after)
        if y in word:
            i = word.index(y)
            mate = walk(board, anchor, -1, len(word)-i)
            return send(mate, anchor, word[:i]+word[i+1:], "known")
        other = walk(board, anchor, 1)
        return send(other, other, word, "probe")

    def scan(tail, event):
        active = tuple(i for i, v in enumerate(count) if v < 4)
        first = walk(board, anchor, 1)
        if reward > 0 and len(tail) == board.count(DOWN):
            # Only one known pair remains. Starting a scan here would
            # falsely include the first card as its own potential mate.
            assert len(tail) == 2 and tail[0] == tail[1]
            return send(first, walk(board, first, 1), (), "finish_pair", letters=active)
        return send(first, first, tail, event, letters=active)

    if reward > 0:
        return scan(word, "scan")
    x, = (i for i in alphabet if count[i] % 2 and i != y)
    assert x not in word
    old_pair = duplicate(word)
    if y in word:
        if old_pair is None and len(word)+2 <= m and (mode == "always" or count[y] == 1):
            if not intervene:
                return scan(word+(x, y), "deferred")
            tag = "forced_once"
        else:
            tag = "new_pair"
        # Triple: take the oldest and newest, leaving the middle copy.
        i = word.index(y)
        old = walk(board, anchor, -1, len(word)-i)
        return send(old, anchor, word[:i]+word[i+1:]+(x,), tag)
    if old_pair and len(word)+2 > m:
        i, j = old_pair
        old = walk(board, anchor, -1, len(word)-i)
        tail = word[:i]+word[i+1:j]+word[j+1:]+(x, y)
        return send(old, anchor, tail, "exit", len(word)+1-j)
    return scan(word+(x, y), "scan")
