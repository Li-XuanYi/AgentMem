"""Build action memory from delayed trial contrasts. Standard library only.

A feature is an ordered subsequence over an opaque alphabet. A prefix
match is the decision to advance to a new phase. Compaction erases the
matched payload. New states, tests and updates are compiled from trials.
"""

from collections import deque
from itertools import product
from math import log, sqrt
from random import Random
from struct import pack


def progress(pattern, state, symbol):
    return state + int(state < len(pattern) and pattern[state] == symbol)


class Machine:
    """Each entry in edits is (trigger, action sign), with later edits winning."""

    def __init__(self, alphabet, edits, *, contrast=False):
        self.alphabet = tuple(alphabet)
        self.edits = tuple(edits)
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("duplicate symbol")
        # Before any edits, the decision has mean zero (fair exploration).
        start = (0,)*len(edits)
        ids, todo = {start: 0}, deque([start])
        moves, outputs = [], []
        while todo:
            state = todo.popleft()
            old = new = 0
            for p, (word, sign) in zip(state, edits):
                old = new
                if p == len(word):
                    new = sign
            outputs.append(new-old if contrast else new)
            row = []
            for x in self.alphabet:
                nxt = tuple(progress(w, j, x) for (w, _), j in zip(edits, state))
                if nxt not in ids:
                    ids[nxt] = len(ids)
                    todo.append(nxt)
                row.append(ids[nxt])
            moves.append(tuple(row))
        # Coarsest stable partition under all possible continuations.
        colors = outputs
        while True:
            types = {}
            labels = []
            for color, row in zip(colors, moves):
                key = (color, tuple(colors[j] for j in row))
                labels.append(types.setdefault(key, len(types)))
            if labels == colors:
                break
            colors = labels
        first = [labels.index(i) for i in range(len(types))]
        self.moves = tuple(tuple(labels[v] for v in moves[u]) for u in first)
        self.values = tuple(outputs[u] for u in first)
        self.contrast = contrast
        self.index = {x: i for i, x in enumerate(self.alphabet)}

    def step(self, state, event):
        j = self.index.get(event)
        return self.moves[state][j] if j is not None else state

    def run(self, word):
        state = 0
        for x in word:
            state = self.step(state, x)
        return self.values[state]

    def pack(self, state=0):
        # Self-contained deployment table for byte alphabets. No training edits needed.
        if max(len(self.moves), len(self.alphabet)) > 255:
            raise ValueError("table too large")
        return (bytes((self.contrast, state, len(self.moves), len(self.alphabet)))
                + bytes(self.alphabet) + b"".join(map(bytes, self.moves))
                + pack(str(len(self.moves))+"b", *self.values))


def advance(buf, event):
    """One resumed step using only the wire representation."""
    _, state, n, size = buf[:4]
    if not 0 <= state < n or len(buf) != 4 + size + n*size + n:
        raise ValueError("malformed state")
    j = buf[4:4+size].find(bytes([event]))
    if j >= 0:
        state = buf[4+size+state*size+j]
    return buf[:1] + bytes([state]) + buf[2:]


def read(buf):
    raw = buf[len(buf)-buf[2]+buf[1]]
    return raw-256 if raw > 127 else raw


class Trials:
    """Sandbox of fresh iid draws from a finite population of tool outcomes.

    Each queried program receives only a mean of signed terminal successes.
    Fit has no interface for inspecting words, actions or per-case outcomes.
    """

    def __init__(self, jobs, seed):
        self._jobs = jobs
        self._rng = Random(seed)
        self.samples = self.queries = self.actions = self.max_bytes = 0

    def query(self, probe, count):
        if not probe.contrast:
            raise ValueError("a difference program is required")
        self.max_bytes = max(self.max_bytes, len(probe.pack()))
        total = 0
        for _ in range(count):
            word, rewards = self._rng.choice(self._jobs)
            diff = probe.run(word)  # new minus old in {-2,-1,0,1,2}
            s = self._rng.choice((-1, 1))
            # E[action sign | word,s] = s * diff / 2, marginally fair.
            action = int(self._rng.randrange(4) < 2+s*diff)
            total += s * (2*rewards[action]-1)
            self.actions += action
        self.samples += count
        self.queries += 1
        return total/count


def fit(alphabet, query, depth=3, rounds=5, screen=512, audit=4096, alpha=.05):
    """Escalate the trigger length if no current proposal passes a fresh audit."""
    edits, logbook = [], []
    cutoff = sqrt(2*log(rounds*depth/alpha)/audit)
    for _ in range(rounds):
        for n in range(1, depth+1):
            best = None
            for word in product(alphabet, repeat=n):
                for sign in (-1, 1):
                    e = (word, sign)
                    probe = Machine(alphabet, edits+[e], contrast=True)
                    if not any(probe.values):
                        continue
                    score = query(probe, screen)
                    if best is None or score > best[0]:
                        best = score, e, probe
            if best is None:
                continue
            train, e, probe = best
            check = query(probe, audit)
            approved = check > cutoff
            logbook.append(dict(length=n, trigger=list(e[0]), sign=e[1],
                                train=train, check=check, threshold=cutoff, accepted=approved))
            if approved:
                edits.append(e)
                break
        else:
            break
    return Machine(alphabet, edits), logbook
