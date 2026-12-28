"""Run frozen policies against unmodified POPGym, one action per step."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile
import json
from pathlib import Path

from .policy import MODES, SIZE, DOWN, act, layout
from .reference import Full


SEEDS = range(740000, 740512)
WIDTHS = (3, 4, 5)
FULL = ("eager", "defer", "cap13")
RESULTS = Path(__file__).parent / "results"


def episode(env, seed, mode, width):
    obs, _ = env.reset(seed=seed)
    player = None if width else Full(mode)
    memory = reward = None
    score = 0.0
    events = Counter()
    path = []
    for step in range(1, 105):
        board = tuple(obs.tolist())
        if width:
            action, memory, event = act(mode, width, memory, board, reward)
            assert isinstance(memory, bytes) and len(memory) == width
            events[event] += 1
        else:
            action = player.act(board, reward)
        path.append(action)
        obs, reward, terminal, timeout, _ = env.step(action)
        score += reward
        if terminal or timeout:
            break
    assert terminal or timeout
    pairs = list(zip(path[::2], path[1::2], strict=True))
    assert all(i != j for i, j in pairs)
    ticks = round(score*52)
    assert abs(score*52-ticks) < 1e-8
    # Every success uncovers two new permanent positions.
    successes = (ticks+len(pairs))//3
    assert 3*successes == ticks+len(pairs) and (successes == 26) == terminal
    row = dict(ticks=ticks, complete=int(terminal), flips=step,
               revisits=step-len(set(path)), stuck=SIZE-len(set(path)),
               clean=player.peak_clean if player else 0, held=player.peak_held if player else 0,
               commitments=events["commit"])
    return row, tuple(tuple(sorted(p)) for p in pairs)


def paired(scale, a, b):
    import numpy as np

    delta = np.array([r["ticks"]-s["ticks"] for r, s in zip(a, b, strict=True)], dtype=int)
    diff = np.array([r["complete"]-s["complete"] for r, s in zip(a, b, strict=True)])
    return dict(mean=float(delta.mean()/scale),
                up=int((delta > 0).sum()), down=int((delta < 0).sum()),
                repaired=int((diff > 0).sum()), harmed=int((diff < 0).sum()))


def inference(delta, scale):
    import numpy as np

    rng = np.random.default_rng(272101)
    n = len(delta)
    observed = abs(sum(delta))
    boot = np.concatenate([rng.choice(delta, size=(500, n)).mean(axis=1)
                           for _ in range(20)])/scale
    # Nonzero differences are sufficient for the paired randomization.
    nz = np.array([d for d in delta if d], dtype=np.int64)
    exceed = 0
    for _ in range(100):
        signs = rng.integers(0, 2, size=(1000, len(nz)), dtype=np.int8)*2-1
        exceed += int((np.abs(signs @ nz) >= observed).sum())
    return dict(mean=sum(delta)/(scale*n), interval=np.quantile(boot, [.025, .975]).tolist(),
                positive=sum(d > 0 for d in delta), negative=sum(d < 0 for d in delta),
                p=(exceed+1)/100001)


def summarize(samples):
    total = len(samples)
    fields = ("complete", "flips", "revisits", "stuck", "commitments")
    out = {k:sum(r[k] for r in samples)/total for k in fields}
    out["successes"] = sum(r["complete"] for r in samples)
    out["return"] = sum(r["ticks"] for r in samples)/(52*total)
    if samples[0]["held"]:
        out.update(held_max=max(r["held"] for r in samples), clean_max=max(r["clean"] for r in samples))
        out.pop("commitments")
    return out


def environment():
    from popgym.envs.concentration import ConcentrationHard
    from popgym.core.deck import Deck
    env = ConcentrationHard()
    hashes = {k.__name__:sha256(Path(getfile(k)).read_bytes()).hexdigest()
              for k in (ConcentrationHard, Deck)}
    assert version("popgym") == "1.0.7"
    assert env.action_space.n == 52 and env.episode_length == 104 and env.facedown_card == DOWN
    return env, dict(sources=hashes, versions={p:version(p) for p in ("popgym", "gymnasium", "numpy")})


def run():
    env, origin = environment()
    rows = {(w, m):[] for w in WIDTHS for m in MODES}
    rows.update({(0, m):[] for m in FULL})
    for i, seed in enumerate(SEEDS, 1):
        paths = {}
        for w, m in rows:
            row, paths[w, m] = episode(env, seed, m, w)
            rows[w, m].append(row)
        for w in WIDTHS:
            assert paths[w, "matched"] == paths[w, "offset"]
        assert paths[5, "implicit"] == paths[0, "eager"]
        if i % 64 == 0:
            print(i, "paired deals", flush=True)
    env.close()
    report = dict(origin=origin, first_seed=SEEDS.start, count=len(SEEDS),
                  episodes=sum(map(len, rows.values())),
                  steps=sum(r["flips"] for a in rows.values() for r in a),
                  matched_paths=len(SEEDS)*len(WIDTHS), eager_paths=len(SEEDS))
    report["reference"] = {m:summarize(rows[0, m]) for m in FULL}
    report["reference_pairs"] = {m:paired(52, rows[0, "defer"], rows[0, m])
                                 for m in ("eager", "cap13")}
    report["budgets"] = {}
    for w in WIDTHS:
        report["budgets"][w] = {
            "means":{m:summarize(rows[w, m]) for m in MODES},
            "offset_minus":{m:paired(52, rows[w, "offset"], rows[w, m]) for m in MODES},
            "implicit_minus":{m:paired(52, rows[w, "implicit"], rows[w, m]) for m in MODES},
            "capacity_d13":{m:layout(m, w, 13)._asdict() for m in MODES}}
    tests = {}
    for m in ("identity", "implicit"):
        delta = [sum(rows[w, "offset"][i]["ticks"]-rows[w, m][i]["ticks"] for w in WIDTHS)
                 for i in range(len(SEEDS))]
        tests[m] = inference(delta, 52*len(WIDTHS))
    first, last = sorted(tests.values(), key=lambda x:x["p"])
    first["holm"] = min(1.0, 2*first["p"])
    last["holm"] = max(first["holm"], last["p"])
    report["primary_offset_minus"] = tests
    return report


if __name__ == "__main__":
    result = run()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"native.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    print(json.dumps(result["primary_offset_minus"], indent=2))
