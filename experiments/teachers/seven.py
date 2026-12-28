"""Post-hoc strengthening of the all-completions bound. No imputation."""
import csv
from hashlib import file_digest
import json
from zipfile import ZipFile

from ..frontier.policy import book, volume
from .floor import DEFAULT, DIGEST, ROOT, window_proof, evidence, summarize


def resources():
    one, two = window_proof()
    need = []
    for d in range(1, 14):
        spec = book(d, one, False)
        assert spec.normal >= min(7, d)
        assert spec.pending >= min(6, d-1)
        need.append(volume(d-1, min(spec.normal, d-1)))
    assert max(need) <= two
    return need


def counterexample():
    """Two zeroes at distance eight both remain hidden on entering the loop."""
    import numpy as np
    from ..commitment.native import environment
    from ..frontier.policy import act
    from .board import start
    layout = [*range(8), 0, *range(8, 13), *range(1, 13), *range(13), *range(13)]
    env, _ = environment()
    try:
        obs = start(env, np.array(layout))
        state = reward = None
        for t in range(104):
            a, state, event = act("front", state, tuple(obs.tolist()), reward)
            if event in ("seam", "loop"):
                permanent = sorted(env.deck["face_up_idx"])
                assert not {0, 8}.intersection(permanent)
                return dict(layout=layout, boundary=event, prior_steps=t, collected=permanent)
            obs, reward, term, timeout, _ = env.step(a)
            assert not term and not timeout
        raise AssertionError("First pass did not reach a loop")
    finally:
        env.close()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with DEFAULT.open('rb') as f:
        assert file_digest(f, 'sha256').hexdigest() == DIGEST
    with ZipFile(DEFAULT) as z:
        rows = [evidence(z, i, distance=7, stop=52) for i in range(3000)]
    out = ROOT / 'results'
    report = dict(status='post hoc', summary=summarize(rows), second_code_counts=resources(),
                  distance_eight=counterexample(), archive=DIGEST)
    with (out/'seven.csv').open('w', encoding='ascii', newline='') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'seven.json').write_bytes((json.dumps(report, indent=2)+'\n').encode())
    print(report['summary'])


if __name__ == '__main__':
    main()
