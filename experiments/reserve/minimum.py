"""Exploratory audit of instance-minimal payload for arbitrary deletion requests."""
from collections import Counter

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.intervals.run import corpus, PRIMARY
from experiments.intervals.writer import HEADER, decode
from .audit import alterations
from .run import REPORTS, ROOT
from .slots import reference
from .union import check, union, worst
from .writer import initial, ranked, serialize, split, stream, unpack


def compact_step(data, incoming):
    w, mode, tiers, counts, d, _ = unpack(data)
    rows = {t.index: t for t in list(decode(data))+incoming}
    order, types, _ = ranked(rows.values(), w, mode, tiers)
    support = union(order, types, ((counts, d),))
    winners = reference(order, types, counts)
    spare = set(support)-set(winners)
    return serialize(w, mode, tiers, counts, d, [rows[i] for i in winners],
                     [rows[i] for i in support if i in spare], PRIMARY)


def audit(sessions, blob):
    w, mode, tiers, counts, _, _ = unpack(blob)
    compact = initial(w, PRIMARY)
    menu = ((counts, 1),)+tuple((m, 0) for m in alterations(counts, tiers))
    rows, total = [], Counter()
    for batch, standard in zip(sessions, stream(sessions, w, PRIMARY), strict=True):
        compact = compact_step(compact, batch)
        rows.extend(batch)
        order, types, sizes = ranked(rows, w, mode, tiers)
        visible, spare = split(compact)
        retained = {t.index for t in visible+spare}
        keep = {t.index for t in visible}
        assert keep == set(reference(order, types, counts))
        assert retained <= {t.index for t in decode(standard)}
        needed = keep.copy()
        for i in keep:
            needed.update(reference(order, types, counts, i))
        assert needed == retained
        for m, _ in menu[1:]:
            needed.update(reference(order, types, m))
        assert needed == set(union(order, types, menu))
        assert len(compact) == HEADER+sum(sizes[i] for i in retained)
        total.update(prefixes=1, saved=len(standard)-len(compact),
                     smaller=int(len(compact) < len(standard)),
                     reserve=len(standard)-HEADER-sum(t.size for t in visible),
                     extra_layouts=sum(sizes[i] for i in needed-retained))
    assert standard == blob
    return dict(total=total, last=len(compact), final_saved=len(blob)-len(compact))


def main():
    files = read(ROOT/"manifest.json")
    sessions, _, _ = corpus()
    rows, total = [], Counter()
    for i, groups in enumerate(sessions):
        path = ROOT/f"state{i}.bin"
        assert checksum(path) == files[path.name]
        row = audit(groups, path.read_bytes())
        rows.append(row)
        total.update(row["total"])
    example = worst((1, 1), (((2, 1), 0),), (1, 2))
    assert example == 2
    result = dict(total=total, final_saved=sum(r["final_saved"] for r in rows),
                  folds=rows, finite=check(), example=example)
    save(REPORTS/"minimum.json", result)
    print(total, result["final_saved"], result["finite"])


if __name__ == "__main__":
    main()
