"""Bounded equality proofs from previously tested transitions.

A rewrite substitutes a word on either side of an established identity, at
any position, leaving its surroundings intact. Never inspect environment data.
"""

from collections import defaultdict, deque


def relations(rows, reps):
    for i, row in enumerate(rows):
        for a, j in enumerate(row):
            if j is not None and reps[i]+(a,) != reps[j]:
                yield reps[i]+(a,), reps[j]


def prove(source, targets, rules, max_nodes=2048):
    """Return a concrete derivation to a representative, or give up safely."""
    dest = set(targets)
    if source in dest:
        return [source]
    instructions = defaultdict(list)
    for a, b in rules:
        if len(b) <= len(a):
            instructions[a].append(b)
        if len(a) <= len(b):
            instructions[b].append(a)
    todo = deque([source])
    found = {source: None}
    while todo and len(found) < max_nodes:
        word = todo.popleft()
        for i in range(len(word)):
            for j in range(i+1, len(word)+1):
                for tail in instructions.get(word[i:j], ()):
                    new = word[:i]+tail+word[j:]
                    if new in found:
                        continue
                    found[new] = word
                    if new in dest:
                        path = []
                        while new is not None:
                            path.append(new)
                            new = found[new]
                        return path[::-1]
                    todo.append(new)
    return []
