"""Post hoc audit of the existing candidates. No fitting or new test split."""
from collections import Counter
from fractions import Fraction
from itertools import product
import random

from .assets import HERE, REPORTS, ROOT, cohort, put, read, verify
from .confirm import transfer
from .faults import corrupt
from .freeze import training
from .paths import merged_parser, parse_training, paths
from .ports import ANCHOR, decode, permitted, signature, solutions


def explanations(records, widths):
    """For each surviving program, give all possible internal flips or a clean stream."""
    survivors = decode(widths, signature(widths, records), "event")
    reasons = Counter()
    worlds = {}
    for word in sorted(survivors):
        errors = [(j, k) for j, path in enumerate(records)
                  for k, edge in enumerate(path) if not permitted(edge, word)]
        if not errors:
            worlds[word] = None
        elif len(errors) == 1:
            reasons["one_failed_check"] += 1
        else:
            (j, k), after = errors
            assert after == (j, k+1)
            trial = corrupt(records[j], k)
            if all(permitted(e, word) for e in trial[k:k+2]):
                worlds[word] = (j, k)
            else:
                reasons["inconsistent_pair"] += 1
    return worlds, reasons


def replay(records, widths):
    """Enumerate clean and every possible reversal without the erasure filter."""
    def feasible(group):
        return solutions(widths, (e for path in group for e in path))
    worlds = {w: None for w in feasible(records)}
    for j, path in enumerate(records):
        for k in range(len(path)-1):
            for w in feasible(records[:j]+[corrupt(path, k)]+records[j+1:]):
                assert w not in worlds
                worlds[w] = (j, k)
    return worlds


def crossing(blocks, metric):
    def change(tag):
        # Each mean is over at most 64 binary programs.
        def score(r):
            return Fraction(r[metric]).limit_denominator(64)
        return sum(score(r["event"])-score(r["consensus"]) for r in blocks[tag+"_rows"])
    c, d = change("clean"), change("damaged")
    assert c < 0 < d
    return dict(clean_sum=str(c), altered_sum=str(d), fraction=str(-c/(d-c)))


def evidence(events, side, rule):
    """Use only observed contacts before this one query. Never combine test stories."""
    episode = []
    for kind, t, args, key in events:
        if kind == 2:
            episode.append((key, args, t, True))
        elif kind == side:
            episode.append((key, (args,), ANCHOR, rule[t] == "live"))
    return [e for path in paths([episode]) for e in path]


def disagreement(outputs, words, q):
    return len({outputs[w[1::2]][q] for w in words}) > 1


def distinct_roles(w):
    return all(a != b for a, b in zip(w[::2], w[1::2]))


def main():
    verify()
    blocks = read(HERE/"results/blocks.json")
    lex, side, policies, _, _ = training()
    rule = policies["contact"]
    texts = [r["input"] for r in read(ROOT/"train5.json")]
    past = set(texts[:4000])
    names, episodes, _ = parse_training([s for s in texts[4000:] if s not in past][:992],
                                         lex, side, rule)
    target = tuple(blocks["roles"]["0"]["rule"])
    widths = (2,)*len(target)
    parse = merged_parser(lex, side, names)
    stream = [(list(parse(r["input"])), r["question"]) for r in cohort("main7")]
    constraints = [evidence(ev, side, rule) for ev, _ in stream]
    assert all(permitted(e, target) for edges in constraints for e in edges)
    outputs = {}
    for bits in product((0, 1), repeat=len(names)):
        word = tuple(x for bit in bits for x in (0, bit))
        outputs[bits] = [transfer(ev, lex, side, rule, word, 0).answer(7, q) for ev, q in stream]
    result = {"mixture": {m: crossing(blocks, m) for m in ("exact", "write", "expected", "certain")}}
    result["current_only"] = {}
    for prior in ("free", "distinct"):
        pool = [w for w in product((0, 1), repeat=len(target))
                if prior == "free" or distinct_roles(w)]
        valid = [[w for w in pool if all(permitted(e, w) for e in edges)] for edges in constraints]
        assert all(target in ws for ws in valid)
        result["current_only"][prior] = dict(
            programs=len(pool), questions=len(valid), unique_rule=sum(len(ws) == 1 for ws in valid),
            answer_disagreement=[q for q, ws in enumerate(valid) if disagreement(outputs, ws, q)])
    print(result["current_only"])
    for tag in ("clean", "damaged"):
        summary, ambiguous = Counter(), []
        for i, row in zip(blocks["ids"], blocks[tag+"_rows"], strict=True):
            group = episodes[8*i:8*i+8]
            records = list(paths(group))
            positions = [(j, k) for j, path in enumerate(records) for k in range(len(path)-1)]
            fault = None
            if tag == "damaged":
                j, k = fault = random.Random(560000+i).choice(positions)
                records[j] = corrupt(records[j], k)
            worlds, rejected = explanations(records, widths)
            assert worlds == replay(records, widths)
            assert worlds[target] == fault
            assert len(worlds)+sum(rejected.values()) == row["event"]["size"]
            summary.update(rejected)
            summary.update(blocks=1, erasure_ambiguous=int(row["event"]["size"] > 1),
                           ambiguous=int(len(worlds) > 1))
            if len(worlds) > 1:
                diff = [q for q in range(len(stream)) if disagreement(outputs, worlds, q)]
                current = {q: [w for w in worlds if all(permitted(e, w) for e in constraints[q])]
                           for q in diff}
                left = [q for q in diff if disagreement(outputs, current[q], q)]
                distinct = [q for q in left if disagreement(
                    outputs, (w for w in current[q] if distinct_roles(w)), q)]
                summary.update(blocks_with_disagreement=int(bool(diff)))
                summary.update(after_current=int(bool(left)), after_distinct=int(bool(distinct)))
                count = Counter(ev[2] for story in group for ev in story if ev and ev[2] >= 0)
                ambiguous.append(dict(block=i, occurrences=[count[t] for t in range(len(names))],
                                      question_indices=diff, after_current=left, after_distinct=distinct,
                                      programs={"".join(map(str, w)): v for w, v in worlds.items()}))
        result[tag] = dict(summary=summary, cases=ambiguous)
        print(tag, summary)
    print(result["mixture"])
    put(REPORTS/"ambiguity.json", result)


if __name__ == "__main__":
    main()
