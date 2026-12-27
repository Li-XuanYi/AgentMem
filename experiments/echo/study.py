"""Held-out closed-loop terminal choices on independently reset tool jobs."""

from collections import Counter
import json
import random

from .learn import learn
from .routing import Unsupported
from .runtime import Program
from .tools import Tools


def crossed(tool, d, rng):
    """Two interleaved histories. Ask the environment to reveal a late choice."""
    word = []
    for _ in range(d):
        pair = [0, 1]
        rng.shuffle(pair)
        for i in pair:
            x = rng.choice(tool.targets)
            word.extend((tool.key("set", x), tool.key("capture", i)))
            if rng.randrange(2):
                word.append(tool.key("advance", rng.randrange(2)))
            if rng.randrange(3) == 0:
                word.append(tool.key("couple", 0))
    if tool.sizes[1] > 2:
        for kind in ("reverse", "rename"):
            if rng.randrange(2):
                word.append(tool.key(kind, 1))
    word.append(tool.key("set", rng.choice(tool.targets)))
    for i in rng.sample([0, 1], 2):
        skip = rng.randrange(d)
        word.extend([tool.key("accept", i)]*skip)
        word.append(tool.key("undo", i))
    if rng.randrange(2):
        word.append(tool.key("couple", 0))
    return word


def replay(model, word, mode, budget):
    """Only the compiled program is available to the controller."""
    code = model.packet()
    p = Program.unpack(code)
    memory = p.start()
    peak = 0
    if mode == "recent":
        # Grant the same decoder. Charge the program and a recent token buffer,
        # even giving the baseline uncharged scratch to replay that buffer.
        width = (len(p.live)-1).bit_length()
        room = max(0, (budget-len(code)-2)*8//width)
        word = word[-room:] if room else []
    for i, event in enumerate(word, 1):
        prev = memory
        memory = p.step(prev, event)
        x, lanes = memory
        for j, lane in enumerate(lanes):
            if mode == "live":
                lanes[j] = []
            elif mode == "one":
                lanes[j] = lane[:1]
            elif mode in ("newest", "oldest"):
                # Give the baseline the learned content and all recoding rules.
                # Force a common insertion convention for every growing lane.
                if len(lane) == len(prev[1][j])+1 and prev[1][j]:
                    rule = p.rules[j][event]
                    left = rule[2]
                    index = 0 if left else -1
                    born = lane[index]
                    lanes[j] = ([born]+prev[1][j] if mode == "newest"
                                else prev[1][j]+[born])
        if mode != "recent":
            # Length and alphabet, not value, determine the encoded byte cost.
            size = 1+sum(2+((len(probe[2])**len(v)-1).bit_length()+7)//8
                         for v, probe in zip(lanes, p.probes, strict=True))
            peak = max(peak, len(code)+size)
            if peak > budget:
                return None, peak
        if i % 37 == 0 or i == len(word):
            saved = p.save(memory)
            if mode != "recent" and len(saved) != size:
                raise AssertionError("invalid size")
            memory = p.restore(saved)
    if mode == "recent":
        peak = len(code)+2+(len(word)*width+7)//8
    return memory[0], peak


def score(t, program, words, budget=512):
    modes = ("learned", "live", "one", "newest", "oldest", "recent")
    out = {m: Counter() for m in modes}
    for word in words:
        choices = {}
        for m in modes:
            a, size = replay(program, word, m, budget)
            # Each distinct choice is executed from scratch in the same world.
            if a not in choices:
                choices[a] = 0 if a is None else t.play(word, a)
            stats = out[m]
            stats.update(jobs=1, success=choices[a], overflow=int(a is None),
                         steps=len(word), restores=(len(word)+36)//37 if m != "recent" else 0)
            stats["peak"] = max(stats["peak"], size)
    return out


def study(mixed, seed):
    t = Tools(seed, mixed)
    try:
        model, log = learn(t.play, len(t.events), len(t.targets), 4)
        assert log["trials"] == t.count and log["steps"] == t.steps
        log["program_bytes"] = len(model.packet())
        log["probes"] = model.probes
        log["channel_sizes"] = [len(p[2]) for p in model.probes]
        rng = random.Random(8000+seed)
        tasks = {}
        for d in (8, 64, 256):
            tasks[str(d)] = score(t, model, [crossed(t, d, rng) for _ in range(32)])
        words = [rng.choices(range(len(t.events)), k=384) for _ in range(64)]
        tasks["uniform"] = score(t, model, words)
        return dict(training=log, evaluation=tasks)
    finally:
        t.close()


def run():
    results = {name: {seed: study(mixed, seed) for seed in (19, 73, 206)}
               for name, mixed in (("sqlite", False), ("mixed", True))}
    t = Tools(19, mixed=True, blend=True)
    try:
        try:
            learn(t.play, len(t.events), len(t.targets), 4)
        except Unsupported as exc:
            results["two_input"] = dict(refused=True, reason=str(exc), trials=t.count)
        else:
            results["two_input"] = dict(refused=False, trials=t.count)
    finally:
        t.close()
    return results


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
