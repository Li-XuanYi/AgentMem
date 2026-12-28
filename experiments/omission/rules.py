"""Finite-state program family. No simulator or task-specific detector required."""

N = 7 * 7 * 4 * 16
ALL = (1 << N) - 1
TABLE = tuple(sum(1 << j for j in range(k, N, 16)) for k in range(16))
ON = tuple(sum(TABLE[k] for k in range(16) if k & (1 << b)) for b in range(4))
# One 64-bit word covers every predicate and update for a given pixel.
WORD = tuple(sum(65535 << (16*m) for m in range(4) if m & value == m)
             for value in range(4))


def describe(program):
    if not 0 <= program < N:
        raise ValueError(program)
    offset, table = divmod(program, 16)
    pixel, mask = divmod(offset, 4)
    return (*divmod(pixel, 7), mask, table)


def advance(q, x, table):
    return (table >> (2*q + x)) & 1


def update(states, events):
    """One Python integer represents one column across every possible program."""
    return ((~states & ~events & ON[0]) | (~states & events & ON[1]) |
            (states & ~events & ON[2]) | (states & events & ON[3]))


def observe(image, target):
    kind, color = target
    packed = 0
    for i, (t, c, _) in enumerate(image.reshape(49, 3)):
        match = int(kind == int(t)) + 2 * int(color is None or color == int(c))
        packed |= WORD[match] << (64*i)
    return packed


def step(q, image, target, program):
    i, j, mask, table = describe(program)
    t, c, _ = image[i, j]
    k, color = target
    x = (not mask & 1 or k == int(t)) and (not mask & 2 or color in (None, int(c)))
    return advance(q, int(x), table)


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit
