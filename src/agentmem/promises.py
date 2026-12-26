"""Compile delayed action contrasts into a stream of stochastic state updates.

The exposed clock is public. Every private state already has an immutable
scalar interpretation which the next update must preserve in expectation.
"""
from dataclasses import dataclass
from itertools import product

from .settle import advance


@dataclass(frozen=True)
class Program:
    initial: int
    depths: tuple
    transitions: tuple
    credits: tuple
    fill: bool = True

    @property
    def margin(self):
        return max(self.depths[-1].values())

    @property
    def width(self):
        return self.initial + 2*self.margin

    def label(self, time, slot):
        lo, hi = self.margin, self.margin+self.initial-1
        d = max(lo-slot, slot-hi, 0)
        shell = self.depths[time]
        if self.fill:
            mid = min(shell.values())
            if lo-mid < slot < hi+mid:
                return (slot-lo+mid-1) % len(shell)
        for k, v in self.depths[time].items():
            if v == d:
                return k
        raise ValueError("unreachable state")

    def read(self, time, slot):
        return self.credits[time][self.label(time, slot)]

    def endpoints(self, time, slot, event):
        state = self.label(time, slot)
        target = self.transitions[time][state][event]
        d = self.depths[time+1][target]
        if self.fill:
            # Interleave classes within the inner interval. The two extremal
            # slots still cover every predecessor. Use the closest bracket.
            base = self.margin-min(self.depths[time+1].values())
            first = base+1+target
            stop = self.width-1-base
            step = len(self.depths[time+1])
            left, right = self.margin-d, self.width-1-self.margin+d
            if first < stop:
                k = min((slot-first)//step, (stop-1-first)//step)
                if k >= 0:
                    left = first+k*step
                r = first+max(0, (slot-first+step-1)//step)*step
                if r < stop:
                    right = r
            if slot in (self.margin-d, self.width-1-self.margin+d):
                return slot, slot
            return left, right
        if d == 0:
            return slot, slot
        return self.margin-d, self.width-1-self.margin+d

    def update(self, time, slot, event, values, draw):
        a, b = self.endpoints(time, slot, event)
        if a == b:
            return a
        p = (values[slot]-values[a])/(values[b]-values[a])
        return b if draw < p else a


def synthesize(transitions, credits, initial, *, budget=None):
    """Find the smallest protected table for a reachable minimal machine."""
    if initial < 1 or len(credits) != len(transitions)+1:
        raise ValueError("invalid dimensions")
    layers = [[{0: 0}]]
    for table, outputs in zip(transitions, credits[1:]):
        if len(outputs) > 5:
            raise ValueError("exact optimizer intended for at most five classes per layer")
        parents = {j: [] for j in range(len(outputs))}
        for i, row in enumerate(table):
            for j in set(row):
                parents[j].append(i)
        layers.append(advance(layers[-1], parents))
    path = [min(layers[-1], key=lambda row: max(row.values()))]
    for layer, table in reversed(list(zip(layers[:-1], transitions))):
        prev = next(row for row in layer
                    if all(row[i] <= path[-1][j] for i, targets in enumerate(table)
                           for j in targets))
        path.append(prev)
    plan = Program(initial, tuple(reversed(path)), tuple(transitions), tuple(credits))
    if budget is not None and plan.width > budget:
        raise OverflowError(plan.width)
    return plan


def learn(effects, initial, *, budget=None):
    """Minimize future credit behavior before allocating the old promise.

    effects[h] is a tuple of externally due contrast outputs. Supply all
    binary prefixes including the root. No latent task labels are used.
    """
    horizon = max(map(len, effects))
    labels, transitions, outputs = {}, [], []
    for t in range(horizon, -1, -1):
        unique, layer, values = {}, [], []
        for h in product((0, 1), repeat=t):
            children = tuple(labels[h+(x,)] for x in (0, 1)) if t < horizon else ()
            key = (effects[h], children)
            if key not in unique:
                unique[key] = len(values)
                values.append(effects[h])
                layer.append(children)
            labels[h] = unique[key]
        if t < horizon:
            transitions.append(tuple(layer))
        outputs.append(tuple(values))
    return synthesize(transitions[::-1], outputs[::-1], initial, budget=budget)
