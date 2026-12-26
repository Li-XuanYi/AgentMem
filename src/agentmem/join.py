"""Learn a stream writer from coupled, delayed action effects.

Each layer is a tuple of successor pairs indexed by the current state. A
candidate is (previous state, next bit), encoded as 2 * state + bit. The
compiler needs neither task traces nor a model of the reward distribution.
"""

from dataclasses import dataclass
from random import Random
from typing import Callable, Iterable

Layer = tuple[tuple[int, int], ...]
Writer = tuple[Layer, ...]
# routes[t][i][j] says whether to flip the second bit at this pair of states.
Route = tuple[tuple[tuple[bool, ...], ...], ...]


def advance(writer: Writer, bits: Iterable[int]) -> int:
    """Consume exactly one bit per layer, with no trace buffer."""
    state = 0
    for layer, bit in zip(writer, bits, strict=True):
        state = layer[state][bit]
    return state


def masses(writer: Writer) -> tuple[float, ...]:
    """Distribution under fair action coins."""
    p = [1.0]
    for layer in writer:
        out = [0.0] * (max(max(pair) for pair in layer) + 1)
        for i, row in enumerate(layer):
            for nxt in row:
                out[nxt] += p[i] / 2
        p = out
    return tuple(p)


def candidates(writer: Writer) -> Writer:
    return writer + (tuple((2*i, 2*i+1) for i in range(len(masses(writer)))),)


@dataclass(frozen=True)
class Contrast:
    """A pair experiment. The score is polarity * reward1 * reward2 on hits."""

    prefix: Writer
    left: int
    right: int
    route: Route
    off_mass: float
    mixing: float
    kappa: float
    thinning: tuple[float, float]

    def gate(self, x: int, y: int, crossed: bool) -> float:
        """Signed probability of retaining the trial at the cut."""
        if crossed:
            if (x, y) in ((self.left, self.right), (self.right, self.left)):
                return -1.0
        elif x == y:
            if x == self.left:
                return self.thinning[0]
            if x == self.right:
                return self.thinning[1]
        return 0.0

    def run(self, size: int, rng: Random, send: Callable[[int, int], None]):
        """Stream fair paired tool choices and return final actions and receipt.

        The callback consumes the two tool choices immediately. Only hit and
        polarity go to the delayed scorer. A missed trial still runs both jobs.
        """
        if size < len(self.prefix):
            raise ValueError("cut exceeds horizon")
        i = j = 0
        crossed = rng.random() < self.mixing
        for layer, flip in zip(self.prefix, self.route, strict=True):
            a = rng.getrandbits(1)
            b = a ^ (crossed and flip[i][j])
            send(a, b)
            i, j = layer[i][a], layer[j][b]
        gate = self.gate(i, j, crossed)
        hit = rng.random() < abs(gate)
        polarity = 2*rng.getrandbits(1) - 1
        relation = polarity * (1 if gate > 0 else -1)
        for _ in range(size - len(self.prefix)):
            bit = rng.getrandbits(1)
            send(bit, bit)
        a = 2*rng.getrandbits(1) - 1
        return a, a*relation, (polarity if hit else 0)


def compile_contrast(writer: Writer, left: int, right: int) -> Contrast:
    """Synthesize a causal pair router and a balanced contrast for two children.

    A Bellman pass maximizes the probability of reaching either cross cell.
    A second, identical-prefix mode supplies the diagonal cells. Discarded
    measurements can still serve their original tasks.
    """
    prefix = candidates(writer)
    p = masses(prefix)
    if not 0 <= left < right < len(p) or min(p[left], p[right]) <= 0:
        raise ValueError("need two distinct reachable candidates in order")
    v = [[float({i, j} == {left, right}) for j in range(len(p))]
         for i in range(len(p))]
    reverse = []
    for layer in reversed(prefix):
        policy, values = [], []
        for a, b in layer:
            row, costs = [], []
            for c, d in layer:
                same = v[a][c] + v[b][d]
                flip = v[a][d] + v[b][c]
                row.append(flip > same)
                costs.append(max(same, flip) / 2)
            policy.append(tuple(row))
            values.append(costs)
        reverse.append(tuple(policy))
        v = values
    cross = v[0][0] / 2  # symmetric policy, one orientation
    m = min(p[left], p[right])
    mixing = m / (cross + m)
    return Contrast(prefix, left, right, tuple(reversed(reverse)), cross,
                    mixing, cross * mixing, (m / p[left], m / p[right]))


@dataclass(frozen=True)
class Memory:
    layers: Writer
    effects: tuple[float, ...]

    def predict(self, bits: Iterable[int]) -> int:
        return 1 if self.effects[advance(self.layers, bits)] >= 0 else -1


def fit(horizon: int, distance: Callable[[Contrast], float],
        calibrate: Callable[[Writer, int], float], *, gap: float,
        max_states: int = 64) -> Memory:
    """Construct reachable residual classes. gap is a known squared L2 gap.

    distance and calibrate expose only aggregate score estimates. The discovery
    order gives canonical labels. Raise if the learned width exceeds the cap.
    """
    if horizon < 1 or gap <= 0 or max_states < 1:
        raise ValueError("horizon, gap and max_states must be positive")
    writer: Writer = ()
    for _ in range(horizon):
        representatives: list[int] = []
        labels = []
        for child in range(2 * len(masses(writer))):
            for group, rep in enumerate(representatives):
                probe = compile_contrast(writer, rep, child)
                if distance(probe) < gap / 2:
                    labels.append(group)
                    break
            else:
                if len(representatives) == max_states:
                    raise OverflowError("memory budget exceeded")
                labels.append(len(representatives))
                representatives.append(child)
        writer += (tuple(zip(labels[::2], labels[1::2], strict=True)),)
    return Memory(writer, tuple(calibrate(writer, i) for i in range(len(masses(writer)))))
