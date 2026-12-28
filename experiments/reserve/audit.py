"""Post hoc outcome audit. The larger histories are oracle checks, never deployment state."""
from collections import Counter
from itertools import product

import numpy as np

from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.intervals.run import corpus, PRIMARY
from experiments.intervals.writer import HEADER
from .run import ROOT, REPORTS
from .slots import cut, depths, packed, reference
from .writer import ranked, split, stream, unpack


def alterations(counts, tiers):
    for delta in product((-1, 0, 1), repeat=len(tiers)):
        if not any(delta) or sum(delta) or sum(t*d for t, d in zip(tiers, delta)) > 0:
            continue
        other = tuple(a+b for a, b in zip(counts, delta))
        if min(other) >= 0 and max(depths(counts, other)) <= 1:
            yield other


def signs(base, erased, truth, totals):
    """Credit is reward with the observation minus reward if it never arrived."""
    a, b, c = map(lambda r: int(r.sum()), (base, erased, truth))
    totals.update(events=1, erase_positive=int(a>b), erase_negative=int(a<b),
                  true_positive=int(a>c), true_negative=int(a<c),
                  sign_mismatch=int(np.sign(a-b) != np.sign(a-c)),
                  opposite=int((a-b)*(a-c) < 0), hidden=int(a == b and a != c),
                  false_alarm=int(a != b and a == c), magnitude_error=abs(b-c),
                  any_change=int(not np.array_equal(erased, truth)),
                  actual_repairs=int((truth & ~base).sum()), actual_harms=int((base & ~truth).sum()),
                  refill_repairs=int((truth & ~erased).sum()), refill_harms=int((erased & ~truth).sum()))


def audit_slots(sessions, game, blob):
    w, _, tiers, counts, _, _ = unpack(blob)
    changes = list(alterations(counts, tiers))
    n = len(tiers)
    verify, final = Counter(), Counter()
    seen = []
    for batch, data in zip(sessions, stream(sessions, w, PRIMARY), strict=True):
        seen.extend(batch)
        visible, spare = split(data)
        win = [t.index for t in visible]
        order, types, sizes = ranked(seen, w, "slots", tiers)
        small, local, _ = ranked(visible+spare, w, "slots", tiers)
        verify.update(prefix=1)
        assert win == reference(order, types, counts)
        assert (win, [t.index for t in spare]) == cut(order, types, counts, [1]*n)
        for other in changes:
            truth = reference(order, types, other)
            got = cut(small, local, other)[0]
            assert got == truth
            verify.update(layouts=1, relocated=int(truth != win),
                          joint=int(sum(a != b for a, b in zip(counts, other)) > 2))
        double = cut(order, types, counts, [2]*n)[1]
        keep = set(win)
        second = reference([i for i in order if i not in keep], types, counts)
        spare_set = set(small)-keep
        assert spare_set <= set(double)
        # A second full independent set versus a second rejected record per tier.
        pool = keep | set(second)
        twin = keep | set(double)
        verify.update(two_tier_over=int(HEADER+sum(sizes[i] for i in twin) > PRIMARY),
                      two_basis_over=int(HEADER+sum(sizes[i] for i in pool) > PRIMARY))
        last = len(seen) == game.required.shape[1]
        if last:
            baseline = game.value(win)
            touched = np.zeros(len(baseline), bool)
            union = set()
        for x in order:
            truth = reference(order, types, counts, x)
            got = cut([i for i in small if i != x], local, counts)[0]
            assert truth == got
            assert set(truth) <= pool and set(truth) <= twin
            bare = [i for i in win if i != x]
            verify.update(deletions=1, selected=int(x in keep), bare_errors=int(truth != bare),
                          one_errors=int(truth != got), two_errors=int(not set(truth) <= twin),
                          second_errors=int(not set(truth) <= pool))
            if last and x in keep:
                union.update(set(truth)-keep)
                actual, erased = game.value(truth), game.value(bare)
                touched |= actual != erased
                signs(baseline, erased, actual, final)
                final.update(replaced=int(truth != bare))
        if last:
            final.update(unique_questions=int(touched.sum()), observations=len(seen),
                         oversized=sum(types[i] == n for i in order),
                         oversize_refs=int(game.required[:, [i for i in order if types[i] == n]].any(1).sum()),
                         one_bytes=sum(sizes[i] for i in spare_set), one_records=len(spare_set),
                         need_bytes=sum(sizes[i] for i in union), need_records=len(union),
                         two_bytes=sum(sizes[i] for i in double), second_bytes=sum(sizes[i] for i in second))
    assert data == blob
    return verify, final


def audit_byte(sessions, game, blob, density, expect):
    w = unpack(blob)[0]
    order, _, sizes = ranked(sum(sessions, []), w, "density" if density else "raw", ())
    arrivals = [[t.index for t in batch] for batch in sessions]
    priorities = {i: j for j, i in enumerate(order)}

    def replay(x=None):
        state = []
        for incoming in arrivals:
            state = packed(sorted(state+incoming, key=priorities.get), sizes, PRIMARY-HEADER, x)
            if x is None:
                entered.update(state)
        return state

    entered = set()
    full = replay()
    assert sorted(full) == sorted(expect)
    final = Counter()
    extra = set()
    keep = set(full)
    baseline = game.value(full)
    touched = np.zeros(len(baseline), bool)
    for x in order:
        truth = replay(x)
        bare = [i for i in full if i != x]
        diff = set(truth)-keep
        extra.update(diff)
        actual, erased = game.value(truth), game.value(bare)
        final.update(observations=1, changed=int(truth != full),
                     cascaded=int(bool(keep-{x}-set(truth))),
                     replaced=int(truth != bare))
        if x not in keep:
            assert x in entered or truth == full
            final.update(forgotten=int(x in entered), survivor_change=int(truth != full),
                         forgotten_effect=int(not np.array_equal(baseline, actual)),
                         forgotten_net=int(actual.sum() != baseline.sum()))
        else:
            signs(baseline, erased, actual, final)
            touched |= actual != erased
    final.update(unique_questions=int(touched.sum()), need_records=len(extra),
                 need_bytes=sum(sizes[i] for i in extra))
    return final


def main():
    files = read(ROOT/"manifest.json")
    old = read(ROOT/"archive16384.json", files["archive16384.json"])
    sessions, _, games = corpus()
    summary = {}
    rows = []
    for i, (groups, game) in enumerate(zip(sessions, games, strict=True)):
        path = ROOT/f"state{i}.bin"
        assert checksum(path) == files[path.name]
        blob = path.read_bytes()
        verify, final = audit_slots(groups, game, blob)
        row = dict(check=verify, slots=final)
        for name in ("raw", "cite"):
            row[name] = audit_byte(groups, game, blob, name == "cite", old["stores"][name][i])
        rows.append(row)
        for k, v in row.items():
            summary.setdefault(k, Counter()).update(v)
        print(i, verify["deletions"], flush=True)
    print(summary)
    save(REPORTS/"audit.json", dict(total=summary, folds=rows))


if __name__ == "__main__":
    main()
