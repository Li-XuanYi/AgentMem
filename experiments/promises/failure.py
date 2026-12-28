"""Post hoc: doing a sequence and treating it as the remaining task differ."""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import permutations, product
import os

from experiments.errands.progress import Program, decode_stages
from .plans import finish, indices, select, subsequences
from .storage import alphabet, machine, SHAPES
from .verify import patterns
from .run import OUT, load, save


def witness(task, original, kept):
    """Shortest word accepted with unearned credits but rejected in the original."""
    start = sum(1 << i for i in kept)
    queue = deque([(original, start, ())])
    visited = set()
    inputs = alphabet(task)
    while queue:
        p, smaller, word = queue.popleft()
        if not p or (p, smaller) in visited:
            continue
        if not smaller:
            return word
        visited.add((p, smaller))
        for x in inputs:
            queue.append((task.advance(p, x), task.advance(smaller, x), word+(x,)))
    return None


def permutations_pass(task, p, kept):
    """A residual only enforces stage order. Check every allowed witness order."""
    mask = sum(1 << i for i in kept)
    orders = [permutations(indices(mask & g)) for g in task.groups]
    return all(finish(task, p, sum(groups, ())) == 0 for groups in product(*orders))


def compare_all():
    counts = Counter()
    for shape in SHAPES:
        for targets in patterns(sum(shape)):
            task = Program(decode_stages(shape), targets)
            for p in machine(task, "ledger")[1]:
                for seq in subsequences(indices(p)):
                    proof = permutations_pass(task, p, seq)
                    assert proof == (witness(task, p, seq) is None)
                    if finish(task, p, seq):
                        assert not proof
                        counts["invalid"] += 1
                    else:
                        counts["all_orders" if proof else "one_order_only"] += 1
    return counts


def label(task, p, mode):
    seq = select(task, p, mode)
    if len(seq) == p.bit_count():
        return "unchanged"
    example = witness(task, p, seq)
    if finish(task, p, seq):
        assert example is not None
        return "plan_invalid"
    return "order_only" if example is not None else "safe_to_erase"


def replay(row):
    from experiments.errands.world import setup
    from .simulation import execute
    env = setup("BabyAI-GoToSeq-v0")
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        path, plans = execute(env, row["seed"], "unsafe")
        good, _ = execute(env, row["seed"], "promise")
    env.close()
    from experiments.errands.world import split
    assert path.start == row["layout"] == good.start and path.truncated and not path.reward
    assert good.reward == row["arms"]["promise"]["reward"] and good.reward > 0
    task = path.program
    seq = plans[0][2]
    original = task.start
    remaining = sum(1 << j for j in seq)
    changes = []
    for t, x in enumerate(path.hits, 1):
        assert remaining == path.before[t-1]
        a, b = task.advance(original, x), task.advance(remaining, x)
        if (a, b) != (original, remaining):
            changes.append(dict(t=t, hits=indices(x), true_remaining=indices(a),
                                assumed_remaining=indices(b)))
        original, remaining = a, b
        if not remaining:
            break
    assert not remaining and original and t < len(path.hits)
    assert all(a == 6 for a in path.actions[t:])
    return dict(seed=row["seed"], widths=row["widths"], targets=row["targets"],
                category=label(task, task.start, "unsafe"), kept=seq,
                abstract_counterexample=witness(task, task.start, seq),
                timeout=len(path.actions), changes=changes,
                split=split(path, good), promise_steps=len(good.actions),
                promise_hits=[(i, indices(x)) for i, x in enumerate(good.hits, 1) if x])


def main():
    assert __debug__ and os.getenv("PYTHONHASHSEED") == "0"
    abstract = {name: Counter() for name in ("promise", "unsafe")}
    for shape in SHAPES:
        for targets in patterns(sum(shape)):
            task = Program(decode_stages(shape), targets)
            for p in machine(task, "ledger")[1]:
                for name, counts in abstract.items():
                    counts[label(task, p, name)] += 1
    natural = {name: Counter() for name in abstract}
    rows = load()
    for r in rows:
        task = Program(decode_stages(r["widths"]), tuple(map(tuple,r["targets"])))
        for name, counts in natural.items():
            counts[label(task, task.start, name)] += 1
    failed = [r for r in rows if not r["arms"]["unsafe"]["success"]]
    with ProcessPoolExecutor(max_workers=int(os.getenv("AGENTMEM_WORKERS", "8"))) as pool:
        cases = list(pool.map(replay, failed))
    tally = Counter(c["category"] for c in cases)
    orders = compare_all()
    print(abstract, natural, tally, orders, flush=True)
    save(OUT / "failures.json", dict(abstract=abstract, natural=natural, orders=orders,
                                      failure_counts=tally, replays=cases), 2)


if __name__ == "__main__":
    main()
