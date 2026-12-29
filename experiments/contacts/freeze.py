"""Fit a lexicon and one rule per template, then freeze every task's predictions."""
from collections import Counter, defaultdict
from itertools import chain
from hashlib import sha256

from .assets import TRAIN, COHORTS, ROOT, read, put, digest, cohort, references, verify
from .language import Memory, induce
from .learn import contacts, fit_unlabelled, loss, paid, witnesses


def logloss(rows, policies):
    groups = {"all": rows, "moved": [], "same_value": [], "unknown": []}
    for row in rows:
        v = dict(row.current)[row.a]
        name = "unknown" if not v or not row.prior else ("moved" if row.prior != v else "same_value")
        groups[name].append(row)
    return {k: {"n": len(group), "loss": {name: loss(group, rule) for name, rule in policies.items()}}
            for k, group in groups.items()}


def identifier(events):
    return sha256(repr(events).encode()).hexdigest()


def training():
    # The two pools do not share an exact input. The unsupervised learner receives strings only.
    all_rows = read(TRAIN)
    raw = [r["input"] for r in all_rows[:4000]]
    seen = set(raw)
    lex = induce(raw)
    parse = lex.parser()
    episodes = [list(parse(s)) for s in raw]
    hits = sum(map(len, episodes))
    if hits != sum(s.count(".") for s in raw):
        raise ValueError("training event omissions")
    side, controls, survivors, report = fit_unlabelled(lex, episodes)
    labels = [r for r in all_rows[4000:] if r["input"] not in seen]
    pool = [(r["input"], r["question"]) for r in labels]
    tests = list(witnesses(lex, side, parse, pool))
    history = [list(parse(s)) for s, _ in pool]
    validation = list(contacts(history[:500], lex.centers, side))
    def judge(i, guess):
        return guess == labels[i]["target"]
    extra, queries = paid(controls, survivors, tests, judge, len(pool))
    report.update(fit=len(raw), events=hits, pool=len(labels), keys=len(lex.sides[side]),
                  endpoints=len(lex.centers), values=len(lex.sides[1-side]), patterns=len(lex.patterns),
                  contact_patterns=len(survivors), tests=len(tests), methods=controls.copy(),
                  queries=queries, prediction=logloss(validation, controls),
                  max_match=max(len(s.encode()) for s, _ in lex.sentences()),
                  bytes=len(Memory(lex, side, controls["live"]).raw))
    controls.update(extra)
    report["program_range"] = [f(len(lex.program(side, p)) for p in controls.values())
                               for f in (min, max)]
    report["contact_program"] = len(lex.program(side, controls["contact"]))
    return lex, side, controls, report, {identifier(e) for e in chain(episodes, history)}


def unique(policies):
    names = defaultdict(list)
    for k, p in policies.items():
        names[tuple(sorted(p.items()))].append(k)
    return [(dict(key), methods) for key, methods in names.items()]


def freeze():
    verify()
    lex, side, policies, report, training_ids = training()
    evaluate = unique(policies)
    parser = lex.parser()
    print("rules", len(policies), len(evaluate), "queries", report["queries"], flush=True)
    manifest = {}
    small_ids = set()
    for key in COHORTS:
        task = int(key[-1])
        rows = cohort(key)
        predicted = defaultdict(list)
        meta = Counter()
        masks = {"fresh": [], "not_train": [], "not_main": []}
        hashes = []
        for row in rows:
            # Parallel policies never get the question during writing.
            states = [Memory(lex, side, p) for p, _ in evaluate]
            log = []
            for event in parser(row["input"]):
                for state in states:
                    state.write(event)
                log.append(event)  # evaluator only, never passed back to a writer
            stamp = identifier(log)
            hashes.append(stamp)
            meta.update(events=len(log), no_events=int(not log),
                        input_bytes=len(row["input"].encode()))
            if key.startswith("main"):
                small_ids.add(stamp)
            masks["not_train"].append(stamp not in training_ids)
            masks["not_main"].append(stamp not in small_ids if key.startswith("large") else True)
            masks["fresh"].append(masks["not_train"][-1] and masks["not_main"][-1])
            for state, (_, methods) in zip(states, evaluate):
                answer = state.answer(task, row["question"])
                for method in methods:
                    predicted[method].append(answer)
        predicted.update(references(key, rows))
        path = ROOT/f"{key}.json"
        put(path, dict(predictions=predicted, masks=masks, event_ids=hashes))
        manifest[path.name] = digest(path)
        report[key] = dict(meta, n=len(rows), distinct=len(set(hashes)),
                           **{k: sum(v) for k, v in masks.items()})
        print(key, report[key], flush=True)
    put(ROOT/"fit.json", report)
    manifest["fit.json"] = digest(ROOT/"fit.json")
    put(ROOT/"freeze.json", manifest)


if __name__ == "__main__":
    freeze()
