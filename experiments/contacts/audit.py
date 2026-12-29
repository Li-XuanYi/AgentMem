"""Post hoc parser and scorer checks, kept separate from the locked primary outcomes."""
from collections import Counter
import runpy
import re

from .assets import TRAIN, ROOT, REPORTS, COHORTS, read, put, previous, cohort, verify
from .freeze import training, identifier, unique
from .language import induce, Memory
from .learn import contacts, fit_unlabelled
from .paths import parse_training, infer_roles, merged_parser
from .faults import run
from .confirm import transfer


def gaps(episodes, lex, side):
    rows = list(contacts(episodes, lex.centers, side))
    result = {}
    for limit in [1, 2, 3, 4, 8, 16, None]:
        viable = {t: {"live", "snap"} for t, (r, _) in enumerate(lex.patterns) if r == side}
        counts = Counter()
        for row in rows:
            if limit is not None and row.gap > limit:
                continue
            for mode in ("snap", "live"):
                if row.b not in row.compatible(mode):
                    viable[row.template].discard(mode)
                    counts[mode] += 1
        result[str(limit)] = dict(bits=sum(len(v)-1 for v in viable.values()),
                                  conflicts=sum(not v for v in viable.values()), refuted=counts)
    return result


def expanded():
    """Same unlabelled estimator, with additional unlabelled in-domain training text."""
    texts = [r["input"] for p in (TRAIN, TRAIN.parents[1]/"qa3/0k.json")
             for r in read(p)[:4000]]
    lex = induce(texts)
    parser = lex.parser()
    history = [list(parser(s)) for s in texts]
    train_ids = {identifier(h) for h in history}
    side, policies, allowed, report = fit_unlabelled(lex, history)
    if any(len(v) != 1 for v in allowed.values()):
        raise ValueError("ambiguous extension")
    policies["legal"] = {t: opts[0] for t, opts in allowed.items()}
    out = dict(training=len(texts), events=sum(map(len, history)), patterns=len(lex.patterns),
               new_writer_bytes=len(lex.program(side, policies["contact"])),
               gaps=gaps(history, lex, side), contacts=report["rows"])
    readers = unique(policies)
    for key in ("main2", "main3", "large2", "large3"):
        inputs = cohort(key)
        preds = []
        counts, matched = 0, 0
        for example in inputs:
            states = [Memory(lex, side, p) for p, _ in readers]
            trace = []
            for event in parser(example["input"]):
                for state in states:
                    state.write(event)
                trace.append(event)
            counts += len(trace)
            matched += identifier(trace) in train_ids
            preds.append({name: state.answer(int(key[-1]), example["question"])
                          for state, (_, names) in zip(states, readers) for name in names})
        targets = cohort(key, True)
        metric = runpy.run_path(str(previous.ROOT/"upstream/babilong/metrics.py"))
        labels = metric["TASK_LABELS"]["qa"+key[-1]]
        scores = {m: sum(metric["compare_answers"](g["target"], row[m], r["question"], labels)
                         for g, row, r in zip(targets, preds, inputs, strict=True)) for m in policies}
        out[key] = dict(events=counts, matches_training=matched, correct=scores)
    return out


def scorer(lex, side, controls, names, target):
    scan = merged_parser(lex, side, names)
    policy = controls["contact"]
    out = {}
    metric = runpy.run_path(str(previous.ROOT/"upstream/babilong/metrics.py"))
    for key in COHORTS:
        task = int(key[-1])
        inputs, truth = cohort(key), cohort(key, True)
        labels = metric["TASK_LABELS"][f"qa{task}"]
        wrong = Counter(r["target"] for r, g in zip(truth, inputs)
                        if not metric["compare_answers"](r["target"], r["target"], g["question"], labels))
        info = dict(self_rejected=wrong)
        if task == 7:
            histories = [list(scan(row["input"])) for row in inputs]
            pred = read(ROOT/f"{key}.json")["predictions"]
            pred["transfer"] = [transfer(events, lex, side, policy, target, 0).answer(7, row["question"])
                                for events, row in zip(histories, inputs)]
            if key.startswith("short"):
                info["unrecognized"] = sum(row["input"].count(".")-len(ev)
                                           for ev, row in zip(histories, inputs))
            def words(text):
                return set(re.findall(r"\b\w+\b", metric["preprocess_output"](text))) & set(labels)
            info["word_match"] = {m: sum(words(text) == {t["target"]}
                                         for text, t in zip(pred[m], truth))
                                  for m in ("transfer", "contact", "gpt4") if m in pred}
            info["strict"] = {m: sum(text.strip().lower() == t["target"] for text, t in zip(pred[m], truth))
                              for m in ("transfer", "contact", "gpt4") if m in pred}
            info["official_transfer"] = sum(metric["compare_answers"](g["target"], a, r["question"], labels)
                                            for g, a, r in zip(truth, pred["transfer"], inputs))
        out[key] = info
    return out


def main():
    verify()
    lex, side, controls, _, _ = training()
    parse = lex.parser()
    old = [list(parse(r["input"])) for r in read(TRAIN)[:4000]]
    table = gaps(old, lex, side)
    names, eps, _ = parse_training([t["input"] for t in read(ROOT/"train5.json")[:4000]],
                                   lex, side, controls["contact"])
    report = infer_roles(eps, names)
    target = tuple(report["0"]["rule"])
    put(REPORTS/"faults.json", run(eps, report))
    native = scorer(lex, side, controls, names, target)
    print(native, table, flush=True)
    more = expanded()
    print(more, flush=True)
    put(REPORTS/"audit.json", dict(gaps=table, self_test=native, additional=more))


if __name__ == "__main__":
    main()
