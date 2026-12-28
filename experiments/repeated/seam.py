"""Exhaust both sides of the second handoff for frozen first groupings."""
from itertools import combinations, product
from experiments.obligations import reference
from experiments.obligations.core import indices
from experiments.obligations.pack import graph, clique, greedy
from .project import options, advance


def verify_seam(rows, groups, reported):
    """All universal lower witnesses and one upper use the generic planning check."""
    summaries = []
    for acts in product(*options(rows, groups)):
        oracle, atoms, _ = advance(rows, groups, acts)
        blocks = list(atoms.values())
        edges, order = graph(oracle, blocks, "adaptive")
        apart = clique(edges, order)
        plan = greedy(oracle, blocks, "adaptive", order)
        assert plan is not None
        assert sum(plan) == (1<<len(rows))-1
        assert all(any(not atom & ~g for g in plan) for atom in blocks)
        assert all(reference.feasible(tuple(oracle.rows[i] for i in indices(g))) for g in plan)
        for a,b in combinations(apart,2):
            assert not reference.feasible(tuple(oracle.rows[i] for i in indices(blocks[a] | blocks[b])))
        summaries.append([list(acts),len(apart),len(plan)])
    assert summaries == reported["tuples"]
    low = min(x for _,x,y in summaries)
    high = min(y for _,x,y in summaries)
    assert low==reported["next_low"]==high==reported["next_high"]
    return low
