"""Exploratory lower bounds, independent of the SAT experiments.

First fit the controller by changing one layer at a time. Then insert winning
paths for failed worlds by subset DP. Only the resulting lookup tables run at
deployment. A stalled search is never evidence of infeasibility.
"""

import json
import time
from pathlib import Path

import numpy as np

from experiments.obligations import expert, game
from experiments.obligations.core import indices


# Support NumPy 1.26 as well as 2.x.
_COUNT = np.fromiter(map(int.bit_count, range(1 << 16)), dtype=np.uint8)


class Search:
    """Offline fitting for a nonempty cut of the 16-cell, three-clue game."""

    def __init__(self, rows, blocks, k):
        self.k, self.depth = k, len(rows[0])
        self.n = len(rows)
        self.world = np.arange(self.n)
        self.atoms = np.empty(self.n, dtype=int)
        for j, b in enumerate(blocks):
            self.atoms[list(indices(b))] = j
        # Fictitious zero after a mistake only defines the partial score.
        self.clues = np.array([[r.get(a, 0) for a in range(16)] for r in rows])
        self.ordered = np.array([sorted(r) for r in rows])
        self.bits = np.array([1 << a for a in range(16)], dtype=np.uint16)
        self.target = np.array([sum(1 << a for a in r) for r in rows], np.uint16)
        self.reply = np.arange(3)
        self.block_count = len(blocks)
        self.program = np.zeros((self.depth, k, 4), int)
        self.codes = np.zeros(len(blocks), int)
        self.local = np.full((self.n, 16), self.depth, int)
        self.local[self.world[:, None], self.ordered] = np.arange(self.depth)
        self.children = []
        prev = {0: 0}
        for h in range(self.depth):
            masks = [m for m in range(1 << self.depth) if m.bit_count() == h + 1]
            # -1 indexes the sentinel with infinite cost, including for an
            # action outside the chosen world's obligations (local ID depth).
            self.children.append(np.array([[prev.get(m ^ (1 << b), -1)
                                            for b in range(self.depth + 1)] for m in masks]))
            prev = {m: j for j, m in enumerate(masks)}

    def prefix(self, depth):
        used = np.zeros(self.n, np.uint16)
        atom = self.atoms
        state = self.codes[atom]
        for layer in self.program[:depth]:
            a = layer[state, 0]
            used |= self.bits[a]
            r = self.clues[self.world, a]
            atom = 3 * state + r
            state = layer[state, 1 + r]
        return used, atom

    def suffix(self, depth):
        masks = np.zeros((self.n, self.k), np.uint16)
        for layer in reversed(self.program[depth:]):
            a = layer[:, 0]
            z = layer[np.arange(self.k), 1 + self.clues[:, a]]
            masks = self.bits[a] | masks[self.world[:, None], z]
        return masks

    def proposal(self, chosen, won, rng, locked):
        """Minimize a surrogate for collateral damage along one winning path.

        Charge each changed action for all winners using the state, or a
        changed pointer for users of that branch. This may count one winner
        more than once. Actual wins are recomputed before accepting a move.
        """
        program = self.program.copy()
        c = self.codes[self.atoms]
        # Count incumbent winners that use each transition, with random weights
        # to avoid paying for exactly the same small groups every iteration.
        cost = (0.15 + rng.random(self.n)**2) * won
        cost[locked] = 50
        edge = []
        for layer in self.program:
            r = self.clues[self.world, layer[c, 0]]
            edge.append(np.bincount(3 * c + r, weights=cost, minlength=3 * self.k)
                        .reshape(self.k, 3))
            c = layer[c, 1+r]
        root = self.atoms[chosen]
        costs = np.zeros((2, self.k))
        costs[-1] = 1.e6
        actions = self.program[:, :, 0]
        old = self.local[chosen, actions]
        reply = self.clues[chosen, actions]
        q = np.arange(self.k)
        plan = []
        jitter = rng.random((self.depth, self.k))
        for h, links in enumerate(self.children):
            d = self.depth - 1 - h
            pointer = self.program[d, q, 1 + reply[d]]
            # Each possible remaining action subset is one row in the DP.
            nxt = links[:, old[d]]
            best = costs.min(1)
            lower = best[links]
            fresh = lower.min(1)[:, None] + edge[d].sum(1) + 0.001 * jitter[d]
            redirect = best[nxt] + edge[d][q, reply[d]] + 0.0005 * jitter[d]
            same = costs[nxt, pointer]
            plan.append((same, redirect, fresh, lower, costs.argmin(1)))
            costs = np.vstack((np.minimum(np.minimum(same, redirect), fresh),
                               np.full(self.k, 1.e6)))
        start = costs[0] + cost[self.atoms == root].sum()
        start[self.codes[root]] = costs[0, self.codes[root]]
        state = initial = start.argmin()
        m = 0
        for d, (same, redirect, fresh, lower, targets) in enumerate(reversed(plan)):
            b = old[d, state]
            edit = same[m, state] > min(redirect[m, state], fresh[m, state])
            if edit and fresh[m, state] < redirect[m, state]:
                b = lower[m].argmin()
                program[d, state, 0] = self.ordered[chosen, b]
            m = self.children[self.depth - d - 1][m, b]
            r = self.clues[chosen, program[d, state, 0]]
            if edit:
                program[d, state, r+1] = targets[m]
            state = program[d, state, r+1]
        codes = self.codes.copy()
        codes[root] = initial
        return codes, program

    def polish(self, rng, steps, verbose=False):
        start = time.perf_counter()
        won = self.target == self.prefix(self.depth)[0]
        best = won.sum()
        record = self.codes.copy(), self.program.copy()
        for i in range(steps):
            if won.all():
                break
            j = rng.choice(np.flatnonzero(~won))
            before = self.codes, self.program
            locked = np.zeros_like(won)
            new = won
            # Try to restore displaced winners before scoring the proposal.
            for _ in range(4):
                self.codes, self.program = self.proposal(j, new, rng, locked)
                new = self.target == self.prefix(self.depth)[0]
                assert new[j]
                if new.sum() >= won.sum() or new.sum() < won.sum() - 3 or not new[locked].all():
                    break
                locked[j] = True
                j = rng.choice(np.flatnonzero(won & ~new))
            temp = 0.38 * (1 - i / steps) + 0.04
            if new.sum() - won.sum() >= -rng.exponential(temp):
                won = new
                if won.sum() > best:
                    best = won.sum()
                    record = self.codes.copy(), self.program.copy()
                    if verbose:
                        print(i, best, round(time.perf_counter() - start, 2), flush=True)
            else:
                self.codes, self.program = before
        self.codes, self.program = record
        return int(best)

    def values(self, d, weights, initial=False):
        if initial:
            # A synthetic sorted prefix gives targets for suffix initialization.
            # Real rollouts always use shared codes, including at the root.
            used = self.bits[self.ordered[:, :d]].sum(1, dtype=np.uint16)
            atom = self.world if d else self.atoms
            n = self.n if d else self.block_count
        else:
            used, atom = self.prefix(d)
            n = 3 * self.k if d else self.block_count
        tail = self.suffix(d + 1)
        absent = self.target[:, None] & ~(used[:, None] | tail)
        misses = _COUNT[absent]
        after = misses[:, None, :] - ((absent[:, None, :] & self.bits[None, :, None]) != 0)
        # A prior code and its response are indivisible, as is each initial
        # public history. Sum world rewards within each such atom and response.
        scores = np.zeros((n, 16, 3, self.k), np.int16)
        np.add.at(scores, (atom[:, None], np.arange(16), self.clues), weights[after])
        return scores

    def improve(self, d, rng, weights, temp, initial=False):
        val = self.values(d, weights, initial)
        layer = self.program[d]
        gains = val[:, layer[:, 0, None], self.reply, layer[:, 1:]].sum(2, dtype=np.int16)
        # Combine the three branches only once. Each column is one possible
        # action and complete deterministic response table for this layer.
        options = (val[:, :, 0, :, None, None] + val[:, :, 1, None, :, None]
                   + val[:, :, 2, None, None, :]).reshape(len(val), 16, -1)
        bound = val.max(3).sum(2, dtype=np.int16)
        if initial:
            gains[:] = 0
        for j in rng.permutation(self.k):
            gains[:, j] = 0
            other = gains.max(1, keepdims=True)
            potential = np.maximum(bound - other, 0)
            upper = potential.sum(0, dtype=np.int16)
            # Heuristically shortlist actions by a relaxed upper bound in
            # which each incoming atom can set its own branch pointers.
            actions = np.flatnonzero(upper >= upper.max() * 0.45)
            mask = np.any(potential[:, actions], axis=1)
            candidates = options[mask, :, :][:, actions, :]
            delta = np.maximum(candidates - other[mask, :, None], 0).sum(0, dtype=np.int16)
            delta = delta + max(0.001, temp) * rng.gumbel(size=delta.shape)
            a, best = divmod(delta.argmax(), delta.shape[1])
            a = actions[a]
            gains[:, j] = options[:, a, best]
            for i in (3, 2, 1):
                best, layer[j, i] = divmod(best, self.k)
            layer[j, 0] = a
        if d == self.depth - 1:
            layer[:, 1:] = 0
        choices = (gains + rng.gumbel(size=gains.shape) * max(0.001, temp / 3)).argmax(1)
        if initial and d:
            return
        if d:
            self.program[d - 1, :, 1:] = choices.reshape(self.k, 3)
        else:
            self.codes[:] = choices

    def search(self, seed=2, sweeps=100, repairs=20000, verbose=False):
        if sweeps < 1 or repairs < 0:
            raise ValueError("need at least one sweep and a nonnegative repair budget")
        rng = np.random.default_rng(seed)
        self.codes[:] = rng.integers(self.k, size=self.codes.shape)
        self.program[:] = rng.integers(self.k, size=self.program.shape)
        self.program[:, :, 0] = rng.integers(1, 16, size=self.program.shape[:2])
        start = time.perf_counter()
        best = (-1, -1)
        weights = np.rint(64 * 0.52 ** np.arange(self.depth + 1)).astype(np.int16)
        for d in reversed(range(self.depth)):
            self.improve(d, rng, weights, 0, initial=True)
        for i in range(sweeps):
            temp = 7 * (1 - i / sweeps) ** 2 if i else 0
            for d in rng.permutation(self.depth):
                self.improve(d, rng, weights, temp)
            misses = _COUNT[self.target & ~self.prefix(self.depth)[0]]
            quality = int((misses == 0).sum()), -int(misses.sum())
            if quality > best:
                best = quality
                record = self.codes.copy(), self.program.copy()
                if verbose:
                    print(i, best, round(time.perf_counter() - start, 2), flush=True)
        self.codes, self.program = record
        wins = self.polish(np.random.default_rng(seed), repairs, verbose)
        program = dict(codes=self.codes.tolist(), layers=self.program.tolist())
        return dict(wins=wins, seed=seed, sweeps=sweeps, repairs=repairs,
                    protected=self.n, k=self.k, depth=self.depth,
                    before_repair=best[0],
                    seconds=time.perf_counter() - start, program=program)


def run():
    results = {}
    for name, source, seed in (("optimum", expert, 2), ("registered", game, 7)):
        rows, _, _, _, blocks = game.cut(source.baseline()[1], 7)
        results[name] = Search(rows, blocks, 8).search(seed=seed)
        print(name, results[name]["wins"], results[name]["seconds"], flush=True)
    path = Path(__file__).parent / "results" / "construct.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
