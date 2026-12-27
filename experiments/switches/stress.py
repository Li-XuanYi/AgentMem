"""After freezing the pilot, stress its reliance on labels and on the read mix."""

from collections import defaultdict
import json

from . import blinding as raw
from .retail_env import build
from .study import events, load_table, score


def transform(frames, mode):
    def visit(x):
        if isinstance(x, list):
            return [visit(y) for y in x]
        if isinstance(x, dict):
            return {("field"+k.encode().hex() if mode == "keys" else k): visit(v)
                    for k, v in reversed(list(x.items()))}
        return x

    if mode in ("keys", "format"):
        return tuple(json.dumps(visit(json.loads(f)), indent=1).encode() for f in frames)
    if mode == "alphabet":
        # Fixed bijection of lower-case letters, preserving JSON tokenization.
        # Touch only quoted text, not JSON null/true/false.
        abc = b"abcdefghijklmnopqrstuvwxyz"
        table = bytes.maketrans(abc, abc[9:]+abc[:9])
        return tuple(b'"'.join(x.translate(table) if i % 2 else x
                               for i, x in enumerate(f.split(b'"'))) for f in frames)
    return frames


def ambiguity(rows, key):
    """An oracle calculation, offline only. Group within task to avoid ID aliases."""
    groups = defaultdict(lambda: [0, 0])
    for r in rows:
        votes = groups[r["task"], key(r)]
        for i, x in enumerate(r["rewards"]):
            votes[i] += x
    conflicts = [ab for ab in groups.values() if min(ab) > 0]
    return dict(conflict_sizes=sorted(map(sum, conflicts)), errors=sum(map(min, conflicts)),
                unresolved_if_zero_errors=sum(map(sum, conflicts)))


def run():
    data = build(raw=True)
    train = [r for r in data if r["split"] == "train"]
    test = [r for r in data if r["split"] == "test"]
    from pathlib import Path
    results = json.loads(Path(__file__).with_name("results.json").read_text("utf8"))
    rows = []
    cases = {mode: [transform(r["frames"], mode) for r in test]
             for mode in ("original", "format", "keys", "alphabet")}
    for seed, saved in enumerate(results["retail"]["runs"]):
        # Reconstruct the frozen fingerprint learner. The released files omit codes.
        multiplier = 257+2*seed
        bank = raw.Bank(train, multiplier, seed)
        rules, _ = raw.discover(bank.query)
        buf = raw.encode(multiplier, rules)
        text_results = {mode: score(test, [raw.predict(buf, frames, 31) for frames in batch])
                        for mode, batch in cases.items()}
        assert text_results["original"] == saved["refined"]["metrics"]
        shifts = {}
        for mode, arm in saved["tables"].items():
            machine = load_table(arm["program"])
            shifts[mode] = {}
            for condition in ("current", "stale", "unavailable"):
                part = [r for r in test if r["channel"] == condition]
                shifts[mode][condition] = score(part, [machine.run(events(r)) for r in part])
        rows.append(dict(raw=text_results, tables=shifts))
    flags = ambiguity(test, lambda r: r["obs"])
    frames = ambiguity(test, lambda r: r["frames"])
    assert frames == flags
    return dict(conflicts=flags, trials=rows)


if __name__ == "__main__":
    print(json.dumps(run()))
