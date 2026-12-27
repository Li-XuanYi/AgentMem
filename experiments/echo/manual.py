"""Semantic control supplied with the private command dictionary."""

from collections import Counter
import json
import random
import zlib

from .study import Tools, crossed


def dictionary(t):
    raw = json.dumps([t.events, t.targets, t.sizes], separators=(",", ":")).encode()
    code = zlib.compress(raw, 9)
    return len(code).to_bytes(2, "big")+code


def manual(code, word):
    events, targets, sizes = json.loads(zlib.decompress(code[2:]))
    pair, saved = [0, 0], [[], []]
    peak = 0
    for step, event in enumerate(word, 1):
        op, k = events[event]
        if op == "set":
            pair = k[:]
        elif op == "advance":
            pair[k] = (pair[k]+1) % sizes[k]
        elif op == "couple":
            pair[0] ^= pair[1] % 2
        elif op == "capture":
            saved[k].append(pair[k])
        elif op in ("undo", "accept"):
            if saved[k]:
                v = saved[k].pop(-1 if sizes[k] == 2 else 0)
                if op == "undo":
                    pair[k] = v
        elif op == "reverse":
            saved[k].reverse()
        elif op == "rename":
            saved[k] = [(x+1) % 3 for x in saved[k]]
        elif op == "erase":
            saved[k] = []
        else:
            raise ValueError("unknown tool")
        peak = max(peak, len(code)+5+sum(((q**len(y)-1).bit_length()+7)//8
                                        for q, y in zip(sizes, saved, strict=True)))
        if step % 37 == 0 or step == len(word):
            # Same length fields, mixed radix and live action as the learner.
            block = bytearray([targets.index(pair)])
            for y, q in zip(saved, sizes, strict=True):
                v = 0
                for digit in y:
                    v = v*q+digit
                width = ((q**len(y)-1).bit_length()+7)//8
                block.extend(len(y).to_bytes(2, "big")+v.to_bytes(width, "big"))
            if len(block)+len(code) > peak:
                raise AssertionError("invalid size")
            pair, saved = targets[block[0]][:], []
            idx = 1
            for q in sizes:
                n = int.from_bytes(block[idx:idx+2], "big")
                width = ((q**n-1).bit_length()+7)//8
                v = int.from_bytes(block[idx+2:idx+2+width], "big")
                row = [0]*n
                for j in reversed(range(n)):
                    v, row[j] = divmod(v, q)
                saved.append(row)
                idx += 2+width
    return targets.index(pair), peak


def run():
    results = []
    for mixed in (False, True):
        for seed in (19, 73, 206):
            t = Tools(seed, mixed)
            try:
                code = dictionary(t)
                rng = random.Random(8000+seed)
                words = [crossed(t, d, rng) for d in (8, 64, 256) for _ in range(32)]
                words.extend(rng.choices(range(len(t.events)), k=384) for _ in range(64))
                held = random.Random(20917+seed)
                other = [crossed(t, 96, held) for _ in range(24)]
                result = dict(seed=seed, mixed=mixed, table=len(code))
                for key, batch in (("main", words), ("active", other)):
                    stats = Counter()
                    for w in batch:
                        a, size = manual(code, w)
                        stats.update(jobs=1, success=t.play(w, a), steps=len(w))
                        stats["peak"] = max(stats["peak"], size)
                    result[key] = stats
                results.append(result)
            finally:
                t.close()
    return results


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
