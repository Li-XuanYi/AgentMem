"""Run the fixed-depth experiments. Standard output is machine-readable."""
import json
import statistics

from sql_workload import table
from trials import Lab, audit, forked, from_table, permutations


def compare(task, gap, n, seed, mode):
    lab = Lab(task, seed, n, mode=mode, skip_delay=True)
    try:
        model = lab.learn(gap, cap=6)
    except OverflowError:
        raw = audit(task)
        # When the cap is exceeded this trial reverts to a fair action.
        from agentmem.join import Memory
        a = audit(task, Memory((((0, 0),),)*len(task.layers), (-1,)))
        b = audit(task, Memory((((0, 0),),)*len(task.layers), (1,)))
        raw.update(success=(a["success"]+b["success"])/2, oracle=a["oracle"],
                   optimal=False, widths=None)
    else:
        raw = audit(task, model)
    raw.update(task=task.name, mode=mode, seed=seed, pairs_per_test=n,
               attempted=lab.total, distances=lab.queries, hit=lab.used,
               cross_ratio=round(statistics.mean(lab.ratios), 4))
    return raw


def run():
    sql = from_table(table(), "sqlite")
    for seed in range(8):
        for task, gap, n in [
            (sql, .375, 2048), (sql, .375, 16384),
            (forked(16, 23+seed, (-1)**seed), 1.28, 2048),
            (permutations(12, 41+seed), 2, 1024)
        ]:
            assert audit(task)["min_gap"] >= gap - 1e-9
            for mode in ("route", "independent-prefix", "independent-tail", "untagged"):
                yield compare(task, gap, n, 891+seed, mode)


if __name__ == "__main__":
    print(json.dumps(list(run()), indent=1))
