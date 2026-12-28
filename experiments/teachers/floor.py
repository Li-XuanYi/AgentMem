"""A boardwise return floor for the frozen default front policy.

Only cards explicitly seen in the public teacher frames enter the proof.
No seeds, imputed ranks, simulator internals, or stochastic assumptions.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DIGEST = '29a763f4441e69388ff8022d3f3600c58270efe93bafbc462354cb2cb1cbb8de'
DEFAULT = ROOT.parents[1] / '.aris' / 's50' / 'POPGym.zip'
DISTANCE = 6


def window_proof():
    """Check all first-pass resource inequalities used in the argument."""
    from ..frontier.policy import TOTAL, book, partition, volume
    assert TOTAL == 2**24
    one, two = (partition('front', second, TOTAL) for second in (False, True))
    for d in range(1, 14):
        size = book(d, one, False)
        assert size.normal >= min(d, DISTANCE)
        assert size.pending >= min(d-1, DISTANCE)
        assert size.states <= one
        assert volume(d-1, min(d-1, DISTANCE)) <= two
    return one, two


def lower_pairs(known, *, distance=DISTANCE, stop=51):
    """At least this many pairs must be collected on a sweep.

    known maps observed positions to their rank. Leave the last position out,
    so this argument never needs the change from the first sweep to the loop.
    """
    if any(not 0 <= i < 52 or not 0 <= v < 13 for i, v in known.items()):
        raise ValueError('invalid observation')
    guarantees = []
    for rank in range(13):
        points = sorted(i for i, v in known.items() if v == rank)
        if len(points) > 4:
            raise ValueError('rank seen at more than four distinct positions')
        points = [i for i in points if i < stop]
        last = -1-distance
        free = 0
        for i in points:
            if i-last > distance:
                free += 1
                last = i
        # The survivors cannot contain two close points. Each match removes
        # at most two of these known cards. Distinct ranks cannot share a pair.
        guarantees.append((len(points)-free+1)//2)
    return guarantees


def evidence(z, i, *, distance=DISTANCE, stop=51):
    import numpy as np
    member = f'POPGym/popgym-ConcentrationHard-v0/train_data_{i}.npz'
    with np.load(BytesIO(z.read(member)), allow_pickle=False) as f:
        obs, r, done = f['obs'], f['reward'], f['done']
    assert obs.shape == (len(r), 1, 52) and 1 <= len(r) <= 104
    assert np.all((0 <= obs) & (obs <= 13))
    assert done[-1] == 1 and not done[:-1].any()
    known = {}
    for pos in range(52):
        labels = set(obs[:, 0, pos].tolist()) - {13}
        if labels:
            assert len(labels) == 1
            known[pos] = labels.pop()
    ticks = np.rint(r*104).astype(int)
    assert np.allclose(ticks, r*104, rtol=0, atol=1e-10)
    assert set(ticks.tolist()) <= {-2, -1, 0, 4}
    k = sum(lower_pairs(known, distance=distance, stop=stop))
    return dict(id=i, revealed=len(known), matches_at_least=k,
                teacher_ticks=int(ticks.sum()), floor_ticks=6*k-104)


def summarize(rows):
    n = len(rows)
    gains = [r['floor_ticks']-r['teacher_ticks'] for r in rows]
    return dict(files=n, teacher=sum(r['teacher_ticks'] for r in rows)/(104*n),
                floor=sum(r['floor_ticks'] for r in rows)/(104*n),
                gap_at_least=sum(gains)/(104*n),
                strict_wins_at_least=sum(g > 0 for g in gains),
                no_worse_at_least=sum(g >= 0 for g in gains),
                unresolved_sign=sum(g <= 0 for g in gains),
                minimum_revealed=min(r['revealed'] for r in rows),
                maximum_revealed=max(r['revealed'] for r in rows),
                revealed_mean=sum(r['revealed'] for r in rows)/n,
                lower_mean_matches=sum(r['matches_at_least'] for r in rows)/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DEFAULT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions are required')
    with args.archive.open('rb') as f:
        from hashlib import file_digest
        if file_digest(f, 'sha256').hexdigest() != DIGEST:
            raise ValueError('unexpected archive')
    policy = ROOT.parent / 'frontier' / 'policy.py'
    code_hash = sha256(policy.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    with ZipFile(args.archive) as z:
        rows = [evidence(z, i) for i in range(3000)]
    result = dict(summary=summarize(rows), archive=DIGEST, window=DISTANCE,
                  policy_lf_sha256=code_hash, partition=window_proof())
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    with (out/'floor.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'floor.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(result)


if __name__ == '__main__':
    main()
