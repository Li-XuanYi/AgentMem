"""Disjoint source blocks and a fixed downstream QA7 reader."""
from itertools import chain, product
from statistics import mean
import random
import runpy

from .assets import (ROOT, REPORTS, cohort, previous, put, read, verify)
from .faults import corrupt, majority
from .freeze import training
from .grade import compare
from .language import Memory
from .paths import infer_roles, merged_parser, parse_training, paths
from .ports import decode, deletion_oracle, permitted, signature


def transfer(events, lex, side, policy, rule, permutation):
    state = Memory(lex, side, policy)
    address = next(t for t, mode in policy.items() if mode == "live")
    for event in events:
        kind, t, args, key = event
        if kind == 2:
            if rule is not None:
                pos = rule[2*t+1] ^ ((permutation >> t) & 1)
                state.write((side, address, args[pos], key))
        else:
            state.write(event)
    return state


def downstream(lex, side, policy, names, target):
    scan = merged_parser(lex, side, names)
    texts = cohort("main7")
    records = [list(scan(r["input"])) for r in texts]
    outputs = {}
    for bits in product((0, 1), repeat=len(names)):
        rule = tuple(chain.from_iterable((0, k) for k in bits))
        states = [transfer(events, lex, side, policy, rule, 0) for events in records]
        outputs[bits] = [s.answer(7, row["question"]) for s, row in zip(states, texts, strict=True)]
    ignored = [transfer(events, lex, side, policy, None, 0).answer(7, row["question"])
               for events, row in zip(records, texts, strict=True)]
    assert ignored == read(ROOT/"main7.json")["predictions"]["contact"]
    # The answer table is fixed for all eight programs before exposing targets.
    gold = cohort("main7", True)
    metric = runpy.run_path(str(previous.ROOT/"upstream/babilong/metrics.py"))
    def hits(values):
        return [metric["compare_answers"](g["target"], v, r["question"], metric["TASK_LABELS"]["qa7"])
                for g, v, r in zip(gold, values, texts, strict=True)]
    table = {bits: hits(out) for bits, out in outputs.items()}
    transfers = [sum(int(e[0] == 2) for e in row) for row in records]
    info = dict(events=sum(map(len, records)), transfers=sum(transfers),
                affected=sum(int(k > 0) for k in transfers),
                ignored=sum(hits(ignored)), last=sum(table[(1,)*len(names)]),
                first=sum(table[(0,)*len(names)]), resolved=sum(table[target[1::2]]),
                reversed_last=[sum(table[bits]) for bits in table],
                correct={"".join(map(str, k)): sum(v) for k, v in table.items()})
    return table, info


def hypotheses(records, widths, programs):
    code = signature(widths, records)
    costs = {v: sum(not permitted(e, v) for p in records for e in p) for v in programs}
    lowest = min(costs.values())
    sets = {name: decode(widths, code, name) for name in ("strict", "edge", "event")}
    sets["two"] = {w for w, n in costs.items() if n <= 2}
    sets["consensus"] = {w for w, n in costs.items() if n == lowest}
    sets["majority"] = set(product(*majority(chain.from_iterable(records), len(widths))))
    if sets["event"] != deletion_oracle(widths, records):
        raise AssertionError("summary disagrees with exhaustive incident-edge erasure")
    return sets


def evaluate(programs, table, target):
    rows = [table[w[1::2]] for w in programs]
    return dict(size=len(programs), exact=int(programs == {target}),
                write=int({w[1::2] for w in programs} == {target[1::2]}),
                excludes=int(target not in programs),
                certain=sum(map(all, zip(*rows))) if rows else 0,
                expected=mean(map(sum, rows)) if rows else 0.)


def pool(rows):
    keys = list(rows[0])
    out = {}
    for name in keys:
        records = [r[name] for r in rows]
        summary = {k: sum(r[k] for r in records) for k in ("exact", "write", "excludes")}
        summary.update({k: mean(r[k] for r in records) for k in ("certain", "expected", "size")})
        summary.update(empty=sum(r["size"] == 0 for r in records))
        out[name] = summary
    pair = compare(*[[r[name]["exact"] for r in rows] for name in ("event", "consensus")])
    for k in ("write", "certain", "expected"):
        diff = [r["event"][k]-r["consensus"][k] for r in rows]
        pair[k] = dict(mean=mean(diff), win=sum(v > 0 for v in diff), loss=sum(v < 0 for v in diff))
    return dict(n=len(rows), methods=out, primary=pair)


def main():
    verify()
    lex, side, policies, _, _ = training()
    inputs = [r["input"] for r in read(ROOT/"train5.json")]
    past = set(inputs[:4000])
    remaining = [s for s in inputs[4000:] if s not in past]
    assert len(remaining) == len(set(remaining)) == 999
    rule = policies["contact"]
    names, episodes, centers = parse_training(inputs[:4000], lex, side, rule)
    report = infer_roles(episodes, names)
    target = tuple(report["0"]["rule"])
    other_names, novel, _ = parse_training(remaining[:992], lex, side, rule)
    assert other_names == names
    width = (2,)*len(target)
    programs = list(product(range(2), repeat=len(target)))
    blocks = []
    for i in range(124):
        part = novel[8*i:8*i+8]
        records = list(paths(part))
        positions = [(j, k) for j, p in enumerate(records) for k in range(len(p)-1)]
        if not positions:
            continue
        j, k = random.Random(560000+i).choice(positions)
        broken = records[:j]+[corrupt(records[j], k)]+records[j+1:]
        assert all(permitted(e, target) for p in records for e in p)
        clean = hypotheses(records, width, programs)
        damaged = hypotheses(broken, width, programs)
        assert target in damaged["event"]
        blocks.append((i, clean, damaged))
    table, reference = downstream(lex, side, rule, names, target)
    results = {"ids": [r[0] for r in blocks], "qa7": reference,
               "source_actors": centers, "roles": report}
    for i, name in enumerate(("clean", "damaged"), 1):
        rows = [{key: evaluate(options, table, target) for key, options in r[i].items()}
                for r in blocks]
        results[name] = pool(rows)
        results[name+"_rows"] = rows
        print(name, results[name], flush=True)
    print(reference)
    put(REPORTS/"blocks.json", results)


if __name__ == "__main__":
    main()
