"""A clash selects missing paths, including the order of co-occurring paths.

Both search policies use the same final certificate and probe planner. The
profile dictionary is identical, so this does not save pre-logging costs.
"""

from itertools import combinations

from .learn import propose
from .negative import proofs


def project(sig, selected):
    return tuple(row for group in sig if (row := tuple(p for p in group if p in selected)))


def quotient(ids, edges, selected):
    aliases, image = {}, [None]*len(ids)
    for sig, i in ids.items():
        word = project(sig, selected)
        image[i] = aliases.setdefault(word, len(aliases))
    return aliases, image, [(image[i], a, image[j], b) for i, a, j, b in edges]


def witness(clash, rejected):
    return min((set(rejected[2*i]) | set(rejected[2*i+1]) for i in clash),
               key=lambda c: (len(c), sorted(c)))


def separate(profiles, image, edges, core, used):
    """Only endpoints on the two conflicting chains nominate a refinement."""
    involved = {v for k in core for v in edges[k][::2]}
    options = {}
    for i, j in combinations(sorted(involved), 2):
        if image[i] != image[j]:
            continue
        a, b = profiles[i], profiles[j]
        paths = sorted({p for sig in (a, b) for group in sig for p in group})
        for size in (1, 2):
            candidates = []
            for keys in combinations(paths, size):
                extra = tuple(p for p in keys if p not in used)
                if extra and project(a, keys) != project(b, keys):
                    candidates.append(extra)
            if candidates:
                for extra in set(candidates):
                    options[extra] = options.get(extra, 0)+1
                break
    # If no witness can be broken the contradiction persists in the fine view.
    if not options:
        return ()
    return min(options, key=lambda q: (-options[q], sum(map(len, q)), q))


class Planner:
    def __init__(self, method):
        self.method = method
        self.chosen = set()
        self.trace = []

    def __call__(self, ids, edges, cap):
        profiles = [None]*len(ids)
        for sig, i in ids.items():
            profiles[i] = sig
        universe = {p for sig in profiles for row in sig for p in row}
        while True:
            coarse, image, arcs = quotient(ids, edges, self.chosen)
            clash, _, paths = proofs(len(coarse), arcs)
            core = witness(clash, paths) if clash else set()
            state = dict(routes=len(self.chosen), views=len(coarse), proof_rows=len(core))
            self.trace.append(state)
            if not core:
                candidate = propose(coarse, arcs, cap)
                if candidate is not None:
                    x, program = candidate
                    return tuple(x[j] for j in image), program
            unseen = universe-self.chosen
            if not unseen:
                return None
            if self.method == "proof" and core:
                selected = separate(profiles, image, edges, core, self.chosen)
                if not selected:
                    return None
                state["added_by_proof"] = selected
            elif self.method == "depth":
                level = min(map(len, unseen))
                selected = sorted(p for p in unseen if len(p) == level)
            elif self.method == "proof":
                # Distinguishable observations can still lack the required
                # last-writer program. This fallback uses no hidden labels.
                selected = [min(unseen, key=lambda p: (len(p), p))]
                state["syntax_fallback"] = 1
            else:
                raise KeyError(self.method)
            self.chosen.update(selected)
