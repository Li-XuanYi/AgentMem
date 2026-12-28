"""Check whether the shared term also recurs on the actual training contexts."""
from collections import Counter

from experiments.fragment_index.data import read, save
from experiments.intervals.learn import train
from experiments.intervals.run import corpus, PRIMARY
from .learn import successors
from .run import REPORTS, prepare
from .shared import decompose
from .writer import run


def main():
    sessions, scores, games = corpus()
    stats = prepare(sessions, games)
    frozen = read(REPORTS/"archive16384.json")["training"]
    folds, total = [], Counter()
    for held, report in enumerate(frozen):
        old = [j for j in range(len(games)) if j != held]
        fold = Counter()
        for i in old:
            ids = [j for j in old if j != i]
            w = train(stats, ids, ["cite"])["cite"]
            data, _ = run(sessions[i], w, PRIMARY)
            selected, backup = successors(data)
            assert all(y is not None for y in backup)
            row = decompose(games[i], scores[i], selected, backup)
            fold.update(row["counts"])
        assert fold["events"] == report["winners"] == report["replaced"]
        folds.append(dict(fold))
        total.update(fold)
    print(total)
    save(REPORTS/"logged.json", dict(total=total, folds=folds))


if __name__ == "__main__":
    main()
