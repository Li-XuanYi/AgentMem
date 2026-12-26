"""Compile a transient one-bit memory for a late choice of credit target.

Requires the optional studies dependencies. A plan is shared by all records.
No auxiliary state or persistent random seed is allowed per record.
"""
from dataclasses import dataclass
from math import exp, isfinite, log


@dataclass(frozen=True)
class Plan:
    reveal: int
    length: int
    gain: float
    slopes: dict
    conflict: tuple = ()
    reason: str = ""

    def step(self, bit, t, symbol, query, random_float):
        """Use fresh private randomness and forget the symbol.

        If reveal == length, additionally call step at t=length with symbol
        None and the revealed query. Otherwise the decoder is already folded
        into the final symbol update.
        """
        if not self.gain:
            raise ValueError("no feasible credit plan")
        if bit not in (-1, 1) or not 0 <= random_float < 1:
            raise ValueError("invalid bit or random input")
        q = query if t >= self.reveal else None
        slope = self.slopes[t, symbol, q]
        return bit if random_float < (1+slope)/2 else -bit

    def response(self, word, q):
        """For checks only. Return E[final bit | initial bit = +1]."""
        from math import prod
        if not self.gain or len(word) != self.length:
            raise ValueError("plan unavailable or wrong word length")
        return prod(self.slopes[key] for key in keys(word, q, self.reveal))


def keys(word, q, reveal):
    for t, x in enumerate(word):
        yield t, x, None if t < reveal else q
    if reveal == len(word):
        yield reveal, None, q


def parity(rows, rhs):
    """Solve over the binary field, carrying a witness for infeasibility."""
    basis = {}
    for j, (row, b) in enumerate(zip(rows, rhs, strict=True)):
        proof = 1 << j
        while row:
            pivot = row.bit_length()-1
            if pivot not in basis:
                basis[pivot] = row, b, proof
                break
            ref, sign, witness = basis[pivot]
            row ^= ref
            b ^= sign
            proof ^= witness
        if not row and b:
            return None, proof
    sol = 0
    for i, (row, b, _) in sorted(basis.items()):
        if b ^ ((row & sol).bit_count() % 2):
            sol |= 1 << i
    return sol, 0


def compile_plan(words, goals, reveal=0):
    """Return optimal bounded gain on the specified finite support.

    goals[q][i] is the requested nonzero multiplier on words[i].
    reveal is the number of symbols consumed when q becomes available.
    Returns gain zero if the shared controller is infeasible. Floating-point
    underflow or a numerical residual above tolerance is an error.
    """
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    words = tuple(map(tuple, words))
    if not words or not words[0] or len(set(words)) != len(words):
        raise ValueError("expected unique nonempty words")
    length = len(words[0])
    if (not isinstance(reveal, int) or not 0 <= reveal <= length
            or any(len(w) != length for w in words) or not len(goals)):
        raise ValueError("invalid timing or empty demands")
    slots, indices, offsets = {}, [], [0]
    masks, negative, logs, labels = [], [], [], []
    for q, goal in enumerate(goals):
        for i, (w, g) in enumerate(zip(words, goal, strict=True)):
            if not isfinite(g) or not 0 < abs(g) <= 1:
                raise ValueError("goals must be nonzero with magnitude at most one")
            mask = 0
            for key in keys(w, q, reveal):
                index = slots.setdefault(key, len(slots))
                mask |= 1 << index
                indices.append(index)
            offsets.append(len(indices))
            masks.append(mask)
            negative.append(int(g < 0))
            logs.append(-log(abs(g)))
            labels.append((q, i))
    bits, proof = parity(masks, negative)
    if bits is None:
        conflict = tuple(x for j, x in enumerate(labels) if (proof >> j) & 1)
        return Plan(reveal, length, 0., {}, conflict, "sign")
    # A x - eta = -log |g|. All costs and eta = -log gain are nonnegative.
    from scipy.sparse import hstack
    m = len(slots)
    a = csr_matrix(([1.]*len(indices), indices, offsets), shape=(len(logs), m))
    matrix = hstack([a, csr_matrix([[-1.]]*len(logs))], format="csr")
    lp = linprog([0.]*m + [1.], A_eq=matrix, b_eq=logs, method="highs")
    if lp.status == 2:
        return Plan(reveal, length, 0., {}, (), "magnitude")
    if not lp.success or max(abs(matrix @ lp.x - logs)) > 1e-7:
        raise ArithmeticError("unreliable log solution")
    slopes = {k: (-1 if (bits >> i) & 1 else 1)*exp(-max(0., lp.x[i]))
              for k, i in slots.items()}
    gain = exp(-max(0., lp.x[-1]))
    if not gain or not all(slopes.values()):
        raise ArithmeticError("gain or update underflow")
    return Plan(reveal, length, gain, slopes)


def deadline(words, goals, min_gain=0.):
    """Latest reveal preserving positive gain at least min_gain, or None."""
    if not 0 <= min_gain <= 1:
        raise ValueError("invalid minimum gain")
    a, b = -1, len(words[0])+1
    best = None
    while b-a > 1:
        k = (a+b)//2
        plan = compile_plan(words, goals, k)
        if plan.gain and plan.gain >= min_gain:
            best, a = plan, k
        else:
            b = k
    return best
