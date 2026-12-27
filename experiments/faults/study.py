"""Public training templates and held-out, forward-only transaction decisions."""

from pathlib import Path
from random import Random
import argparse
import json

from .learn import learn
from .worlds import Workload, outside, random_route


def execute(env, model, script, rng, period=32):
    state, last, width, peak = 0, 0, 0, 0
    # A value-independent sufficient buffer size. This portable implementation
    # tracks the current length bound by the serialized record length.
    width = len(model.rows)
    with env.execute() as (send, finish):
        for i, op in enumerate(script, 1):
            last = rng.getrandbits(1)
            send(op, last)
            state = model.step(state, op, last)
            if model.tail is not None:
                width = max(len(model.rows), width+len(model.rows)-1-model.rows[-1][op])
            assert state.bit_length() <= width
            peak = max(width, peak)
            if i % period == 0:
                payload = state.to_bytes((width+7)//8, "little")
                state = int.from_bytes(payload, "little")
        truth = finish()
    return [int(state & 1 == truth), int(last == truth), peak]


def test(env, program, seed):
    rng = Random(seed*1000)
    counters = {}
    for tag in ("deep", "mixed"):
        ok = last = width = longest = 0
        start = env.executed
        for i in range(64):
            route = seed*200+i
            script = (outside(env, 24, 1024, route) if tag == "deep" else
                      random_route(env, 256, route))
            a, b, w = execute(env, program, script, rng)
            ok += a
            last += b
            width, longest = max(w, width), max(longest, len(script))
        counters[tag] = dict(correct=ok, latest=last, streams=64, peak=width,
                             longest=longest, actions=env.executed-start)
    return counters


def experiment(name, seed):
    cost = {}
    for mode in ("identify", "target"):
        env = Workload(name, seed)
        program, audit = learn(env.anchors(), 5, env.lab, mode)
        cost[mode] = dict(jobs=audit["jobs"], physical_steps=env.executed,
                          symbols=audit["symbols"], ruled_out=audit["ruled_out"],
                          addresses=audit["cached_addresses"], checks=audit["probes"])
        assert env.episodes == audit["jobs"] and audit["probes"] <= audit["max_runs"]
        if mode == "identify":
            baseline = program
        elif program != baseline:
            raise AssertionError("programs differ")
    result = dict(name=name, seed=seed, cost=cost, program=vars(program),
                  anchors=env.anchors(), roles=env.roles, tests=test(env, program, seed))
    if seed == 31000:
        result["audit"] = audit
    return result


def study():
    return [experiment(name, seed) for name in ("sql", "deque") for seed in range(31000, 31008)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), indent=2, sort_keys=True)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
