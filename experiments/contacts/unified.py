"""A common byte layout, written in full before dispatching any question."""
from collections import defaultdict
from dataclasses import replace
from itertools import chain
import argparse
import json
import re
import runpy

from .assets import (COHORTS, HERE, ROOT, TRAIN, REPORTS, cohort, references, read, put,
                     previous, digest, verify)
from .freeze import identifier
from .grade import compare
from .language import Memory, induce
from .learn import fit_unlabelled
from .paths import merged_parser, parse_training, paths
from .ports import solutions


class Writer:
    """Base records plus five projections of a directed ternary event."""
    def __init__(self, lex, side, policy, rules, mode="learn"):
        self.base = Memory(lex, side, policy)
        self.rules, self.mode = rules, mode
        self.address = next(t for t, m in policy.items() if m == "live")
        self.n = len(lex.centers)
        self.k = len(self.base.keys)
        prefix = len(self.base.raw)
        self.raw = bytearray(prefix+2*self.k+2*self.n*self.k+self.n**2)
        self.base.raw = memoryview(self.raw)[:prefix]
        self.index = memoryview(self.raw)[prefix:]

    def write(self, event):
        kind, t, endpoints, x = event
        if kind != 2:
            self.base.write(event)
            return
        left, right = self.rules[2*t:2*t+2]
        a, b = endpoints[left], endpoints[right]
        self.base.write((self.base.side, self.address, b, x))
        src = self.base.lex.centers.index(a)
        dst = self.base.lex.centers.index(b)
        obj = self.base.keys.index(x)
        d, n, k = self.index, self.n, self.k
        if self.mode in ("last", "fifo"):
            amount = 3 if self.mode == "last" else (len(d)//3)*3
            d[3:amount] = bytes(d[:amount-3])
            d[:3] = bytes((src+1, dst+1, obj+1))
            return
        d[obj] = src+1
        d[k+obj] = dst+1
        d[2*k+src*k+obj] = dst+1
        d[2*k+n*k+dst*k+obj] = src+1
        d[2*k+2*n*k+src*n+dst] = obj+1

    def answer(self, task, question):
        if task != 5:
            return self.base.answer(task, question)
        d, n, k = self.index, self.n, self.k
        names = self.base.lex.centers
        objects = self.base.keys
        toks = re.findall(r"\w+", question)
        who = [names.index(w) for w in toks if w in names]
        what = [objects.index(w) for w in toks if w in objects]
        # Read interface fixed from query forms only.
        src = dst = obj = None
        if len(who) == 2 and not what:
            src, dst = who
            wanted, values = 2, objects
            ix = 2*k+2*n*k+src*n+dst
        elif len(what) == 1 and len(who) <= 1:
            obj = what[0]
            values = names
            if not who:
                wanted = int("received" in toks)
                ix = k*wanted+obj
            elif "did" in toks:
                src = who[0]
                wanted, ix = 1, 2*k+src*k+obj
            else:
                dst = who[0]
                wanted, ix = 0, 2*k+n*k+dst*k+obj
        else:
            return ""
        if self.mode in ("last", "fifo"):
            for j in range(0, len(d)-2, 3):
                if not d[j]:
                    break
                if all(z is None or z+1 == d[j+i] for i, z in enumerate((src, dst, obj))):
                    return values[d[j+wanted]-1]
            return ""
        return values[d[ix]-1] if d[ix] else ""


def compile_writer():
    text = [x["input"] for p in (TRAIN, TRAIN.parents[1]/"qa3/0k.json")
            for x in read(p)[:4000]]
    lex = induce(text)
    scan = lex.parser()
    streams = [list(scan(x)) for x in text]
    side, policies, allowed, _ = fit_unlabelled(lex, streams)
    policy = policies["contact"]
    if allowed != {t: [m] for t, m in policy.items()}:
        raise ValueError("different modes")
    transfers = [x["input"] for x in read(ROOT/"train5.json")[:4000]]
    names, old, _ = parse_training(transfers, lex, side, policy)
    graph = set(chain.from_iterable(paths(old)))
    candidates = solutions((2,)*(2*len(names)), graph)
    if len(candidates) != 1:
        raise ValueError("ambiguous directions")
    rules = next(iter(candidates))
    suffix = {s[len(a):] for s, (_, _, a, _) in lex.sentences()}
    actors = {k.split()[0] for row in transfers for raw in row.split(".")
              if (k := raw.strip()) and k[len(k.split()[0]):]+"." in suffix}
    lex = replace(lex, centers=tuple(sorted(set(lex.centers) | actors)))
    parser = merged_parser(lex, side, names)
    train = {identifier(list(parser(row))) for row in text+transfers}
    program = json.dumps([json.loads(lex.program(side, policy)), names, rules],
                         separators=(",", ":")).encode()
    info = dict(program_bytes=len(program), direction=list(rules),
                memory=len(Writer(lex, side, policy, rules).raw), lexicon=len(lex.centers),
                templates=len(lex.patterns)+len(names))
    return lex, side, policy, rules, parser, info, train


SETS = ("main5", "large5")+COHORTS


def freeze():
    verify()
    lex, side, policy, rules, parser, report, train = compile_writer()
    files, main = {}, set()
    print(report, flush=True)
    for key in SETS:
        examples = cohort(key)
        task = int(key[-1])
        methods = {"learn": rules}
        if task == 5:
            methods.update(english=(0, 1)*(len(rules)//2), reversed=(1, 0)*(len(rules)//2),
                           last=rules, fifo=rules)
        outputs, events, hashes = defaultdict(list), 0, []
        for row in examples:
            writers = {m: Writer(lex, side, policy, pair, m) for m, pair in methods.items()}
            trace = []
            for event in parser(row["input"]):
                for w in writers.values():
                    w.write(event)
                trace.append(event)
            events += len(trace)
            hashes.append(identifier(trace))
            for tag, w in writers.items():
                outputs[tag].append(w.answer(task, row["question"]))
        if key.startswith("main"):
            main.update(hashes)
        outputs.update(references(key, examples))
        fresh = [s not in train and (s not in main or not key.startswith("large")) for s in hashes]
        report[key] = dict(n=len(hashes), events=events, unique=len(set(hashes)),
                           novel=sum(fresh), train_overlap=sum(h in train for h in hashes))
        path = ROOT/f"common_{key}.json"
        put(path, dict(predictions=outputs, fresh=fresh))
        files[key] = digest(path)
        print(key, report[key], flush=True)
    put(ROOT/"unified.json", dict(files=files, stats=report))


def grade():
    verify()
    meta = read(ROOT/"unified.json")
    if meta != read(HERE/"results/unified.json"):
        raise ValueError("frozen hashes differ")
    metric = runpy.run_path(str(previous.ROOT/"upstream/babilong/metrics.py"))
    results = {}
    for key in SETS:
        path = ROOT/f"common_{key}.json"
        if digest(path) != meta["files"][key]:
            raise ValueError("changed predictions")
        info = read(path)
        labels = metric["TASK_LABELS"]["qa"+key[-1]]
        text, gold = cohort(key), cohort(key, True)
        for name, mask in [(key, [True]*len(gold)), ("new_"+key, info["fresh"])]:
            hits = {}
            strict = {}
            for m, values in info["predictions"].items():
                pairs = [(t["target"], x, r["question"]) for t, x, r, ok in
                         zip(gold, values, text, mask, strict=True) if ok]
                hits[m] = [bool(metric["compare_answers"](g, x, q, labels)) for g, x, q in pairs]
                strict[m] = sum(g.lower().strip() == x.lower().strip() for g, x, _ in pairs)
            results[name] = dict(n=sum(mask), correct={m: sum(v) for m, v in hits.items()},
                                 strict=strict, comparisons={m: compare(hits["learn"], v)
                                 for m, v in hits.items() if m != "learn"})
        print(key, results[key]["correct"], results[key]["strict"]["learn"], flush=True)
    put(REPORTS/"common.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "grade"))
    globals()[cli.parse_args().stage]()
