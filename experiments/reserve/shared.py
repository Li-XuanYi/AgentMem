"""Exploratory separation of common successor effects from winner-specific interaction."""
from collections import Counter, defaultdict

import numpy as np

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.intervals.run import corpus
from .learn import successors
from .run import REPORTS, ROOT


def decompose(game, scores, ids, replacements):
    result = Counter()
    base = game.value(ids).astype(int)
    slates = np.asarray(sorted(ids))[np.argsort(-scores[:, sorted(ids)], axis=1, kind="stable")[:, :5]]
    changes = np.zeros(len(base), int)
    nonadditive = np.zeros(len(base), int)
    classes = defaultdict(list)
    for x, y in zip(ids, replacements, strict=True):
        classes[y].append(x)
    for y, xs in classes.items():
        present = [] if y is None else [y]
        common = game.value(ids+present).astype(int)-base
        result.update(groups=1, common_questions=int(np.count_nonzero(common)),
                      groups_with_effect=int(common.any()),
                      copies=len(xs)*int(np.count_nonzero(common)))
        for x in xs:
            without = [i for i in ids if i != x]
            erased = game.value(without).astype(int)
            true = game.value(without+present).astype(int)
            effect = true-erased
            interaction = effect-common
            assert not ((interaction != 0) & ~(slates == x).any(axis=1)).any()
            changes += effect != 0
            nonadditive += interaction != 0
            a, b = (base-true).sum(), (base-erased-common).sum()
            result.update(events=1, changed=int(np.count_nonzero(effect)),
                          copied=int(np.count_nonzero((effect != 0) & (effect == common))),
                          different=int(np.count_nonzero(interaction)),
                          interaction_rows=int(interaction.any()), scalar_missed=int(a != b),
                          sign_missed=int(np.sign(a) != np.sign(b)))
    assert nonadditive.max() <= 5
    result.update(unique=int(np.count_nonzero(changes)),
                  unique_nonadditive=int(np.count_nonzero(nonadditive)))
    return dict(counts=result, multiplicities=sorted(changes[changes > 0].tolist(), reverse=True),
                group_sizes=sorted(map(len, classes.values()), reverse=True))


def main():
    _, scores, games = corpus()
    files = read(ROOT/"manifest.json")
    total = Counter()
    rows = []
    for i, (game, z) in enumerate(zip(games, scores, strict=True)):
        path = ROOT/f"state{i}.bin"
        assert checksum(path) == files[path.name]
        report = decompose(game, z, *successors(path.read_bytes()))
        rows.append(report)
        total.update(report["counts"])
    print(total)
    print([row["multiplicities"] for row in rows])
    save(REPORTS/"shared.json", dict(total=total, folds=rows))


if __name__ == "__main__":
    main()
