"""One call, one public board, one 24-bit register. No action log or clock."""
from functools import lru_cache
from math import perm
from typing import NamedTuple

from ..commitment.policy import Layout, pack_pair, rank, spans, unpack_pair, unrank, volume

MODES = ("front", "old", "ordinal", "reverse", "same_new", "same_old")
TOTAL = 1 << 24


class Book(NamedTuple):
    normal: int
    pending: int
    states: int
    full: bool


@lru_cache(None)
def book(d, cap, old):
    """Only public sizes are cached. A full alphabet cannot extend on failure."""
    for k in range(d, 0, -1):
        base = volume(d, k)
        if base > cap:
            continue
        if d == 1:
            return Book(k, k, base, True)
        if old:
            for n in range(min(d-1, k), 0, -1):
                used = base + sum(s for _, _, s in spans(d, k, n))
                if used <= cap:
                    return Book(k, n, used, False)
        elif k == d:
            return Book(k, k, base, True)
        elif (total := base+k*perm(d-1, k)) <= cap:
            return Book(k, k, total, True)
        elif (total := base+perm(d-1, k-1)) <= cap:
            return Book(k, k-1, total, False)
    raise ValueError((d, cap, old))


@lru_cache(None)
def pending_only(d, k, budget):
    """The board rules out a normal first flip, so no separate tag is needed."""
    for n in range(min(d-1, k), 0, -1):
        used = sum(s for _, _, s in spans(d, k, n))
        if used <= budget:
            return Layout(k, n, used)
    raise ValueError("insufficient pending capacity")


def partition(mode, second, total):
    if mode == "ordinal":
        return 0
    if second:
        return total//2
    return total//3 if mode == "reverse" else 2*total//3


def hop(board, start, step, n=1):
    down = max(board)  # At least one face-down card on nonterminal hops.
    for delta in range(1, len(board)+1):
        pos = (start+step*delta) % len(board)
        if board[pos] == down:
            n -= 1
            if n == 0:
                return pos
    raise ValueError("no reachable mate")


def send_new(word, letters, y, spec):
    """Replay the probe y as an ordinary first flip after appending x."""
    k = spec.normal
    if len(word) <= k:
        return rank(word, letters), "replay"
    assert len(word) == k+1
    j = word.index(y)
    if not spec.full and j > 0:
        return rank(word[1:], letters), "trim"
    reduced = tuple(i for i in letters if i != y)
    saved = word[:j]+word[j+1:]
    n = spec.pending
    local = rank(saved[len(saved)-n:], reduced)-volume(len(reduced), n-1)
    base = volume(len(letters), k)
    if spec.full:
        return base+local*k+j, "full"
    assert j == 0
    return base+local, "edge"


def read_new(code, letters, y, spec):
    k = spec.normal
    extra = code-volume(len(letters), k)
    if extra < 0:
        word = unrank(code, letters)
        if y not in word:
            return word, 0
        j = word.index(y)
        return word[:j]+word[j+1:], len(word)-j
    local, j = divmod(extra, k) if spec.full else (extra, 0)
    reduced = tuple(i for i in letters if i != y)
    word = unrank(local+volume(len(reduced), spec.pending-1), reduced)
    return word, k+1-j


def act(mode, memory, board, reward, *, total=TOTAL, copies=4,
        tight=False, match=False, reuse=False, shared=False):
    """Return action, fixed-width state and a write-only diagnostic label.

    A smaller public number of codewords and a shorter board are allowed
    only for exhaustive tests. All live games use 52 cells and 2**24 codes.
    """
    size = len(board)
    down = size//copies
    if mode not in MODES or not 0 < total <= TOTAL or copies not in (2, 4) or size != copies*down:
        raise ValueError((mode, size, total))
    if reward is None:
        if memory is not None or any(i != down for i in board):
            raise ValueError("reset")
        return 0, bytes(3), "scan"
    if len(memory) != 3 or (raw := int.from_bytes(memory, "little")) >= total:
        raise ValueError("register")
    visible = [i for i, x in enumerate(board) if x != down]
    v = len(visible)
    counts = [0]*down
    for i in visible:
        counts[board[i]] += 1
    active = tuple(i for i, n in enumerate(counts) if n < copies)
    one = partition(mode, False, total)
    assert not reuse or mode == "old"
    assert not shared or (mode == "front" and tight)
    if tight:
        # At a first response no rank can retire. At a second response
        # the new alphabet applies to the NEXT first flip, not this decode.
        assert mode in ("front", "old") and not match
        one = book(len(active), 15*total//16, mode == "old" or shared).states
    two = partition(mode, True, total)
    second = reward != 0
    border = two if second else one
    first_pass = raw < border
    anchor = visible[-1]
    token = raw
    crossed = False
    if not first_pass:
        token, pos = divmod(raw-border, v)
        anchor = visible[pos]
        if second:
            token, crossed = divmod(token, 2)
    y = board[anchor]
    odd = [i for i, n in enumerate(counts) if n % 2]

    def send(action, value, event):
        assert 0 <= value < total and 0 <= action < size
        return action, value.to_bytes(3, "little"), event

    def first_book(alphabet, lights, front):
        cap = one if front else (total-one)//lights
        return book(len(alphabet), cap, front and mode in ("old", "same_old"))

    def limit(alphabet, lights, front, spec):
        if front and match:
            return min(book(len(alphabet), one, o).normal for o in (True, False))
        if front and mode in ("same_new", "same_old"):
            # Equalize both policies at the same ordinary prefix lengths,
            # short enough that neither commitment has to truncate.
            newer = book(len(alphabet), one, False)
            older = book(len(alphabet), one, True)
            return min(older.pending, newer.pending)
        return spec.normal

    if not second:
        x, = odd
        spec = first_book(active, v, first_pass)
        direct = first_pass and reuse and x != y
        if not direct:
            assert token < spec.states
        if direct or (first_pass and mode in ("old", "same_old")
                      and token >= volume(len(active), spec.normal)):
            layout = Layout(*spec[:3])
            if direct:
                layout = pending_only(len(active), spec.normal, one)
                assert token < layout.states
                token += volume(len(active), spec.normal)
            word, j = unpack_pair(token, active, x, layout)
            # The newly issued old mate or a permanent card is rightmost.
            cursor = hop(board, anchor, 1, j)
            action = cursor
            event = "cash"
        else:
            assert x == y
            word, j = read_new(token, active, y, spec)
            if j:
                cursor, action = anchor, hop(board, anchor, -1, j)
                event = "known"
            else:
                action = cursor = hop(board, anchor, 1)
                event = "probe"
                if first_pass and anchor == size-1:
                    first_pass = False
                    # On a miss, x and y now belong to the loop codebook.
                    k = first_book(active, v, False).normal
                    word = word[-k:]
                    event = "seam"
        if match and first_pass and event in ("cash", "known"):
            common = min(book(len(active), one, o).pending for o in (True, False))
            word = word[-common:] if common else ()
        letters = tuple(i for i in active if i != x)
        assert x not in word
        places = 1 if first_pass else 2*(v+1)
        budget = two if first_pass else (total-two)//places
        if budget < 1:
            raise ValueError("no room for address")
        while (number := rank(word, letters)) >= budget:
            word = word[1:]
        if first_pass:
            return send(action, number, event)
        order = sum(i < cursor for i in visible) + int(action < cursor)
        wrap = int(event in ("probe", "seam") and action < anchor)
        return send(action, two+(2*number+wrap)*(v+1)+order, event)

    # y is the newer endpoint. On a success x=y, including retirement.
    x = y
    if reward < 0:
        x, = (i for i in odd if i != y)
    letters = tuple(i for i in active if i != x)
    word = unrank(token, letters)
    lights = v+1 if reward > 0 else v-1
    if reward < 0 and y in word:
        # The two temporary cards go down before the next action.
        spec = first_book(active, lights, first_pass)
        if first_pass and mode in ("old", "same_old"):
            i = word.index(y)
            old = hop(board, anchor, -1, len(word)-i)
            assert visible[-2:] == [anchor-1, anchor]
            last = max(old, visible[-3] if v > 2 else -1)
            direct = reuse and last != old and board[last] != y
            layout = (pending_only(len(active), spec.normal, one)
                      if direct else Layout(*spec[:3]))
            tail = (word[:i]+word[i+1:]+(x,))[-layout.pending:]
            code = pack_pair(tail, anchor-last, active, y, layout)
            if direct:
                code -= volume(len(active), spec.normal)
            assert 0 <= code < layout.states
            return send(old, code, "visible_old" if direct else "pay_old")
        code, event = send_new(word+(x,), active, y, spec)
        assert code < spec.states
        if first_pass:
            return send(anchor, code, event)
        # Only x disappears from the currently visible set.
        ordinal = visible.index(anchor)-int(not crossed)
        assert 0 <= ordinal < lights
        return send(anchor, one+code*lights+ordinal, event)

    if reward < 0:
        word += (x, y)
    action = hop(board, anchor, 1)
    front = first_pass and anchor < size-1
    spec = first_book(active, lights, front)
    k = limit(active, lights, front, spec)
    token = rank(word[-k:] if k else (), active)
    if front:
        return send(action, token, "scan")
    ordinal = sum(i < action for i in visible)
    if reward < 0:
        # action follows y with no dark cell between. For a non-crossing
        # probe, x<y. For a crossing probe x>y, and y<action<x.
        if crossed:
            ordinal -= 1
        elif action > anchor:
            ordinal -= 2
    assert 0 <= ordinal < lights
    return send(action, one+token*lights+ordinal, "loop")
