"""User-disjoint retrospective study on two tau-bench domains."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .compile import (LIMITS, correct, genealogy, learn, opportunities,
                      read_decoder, score, write_decoder)
from .credit import Bank, Receipt, compact, encode_program, issue, load_program, state
from .events import records


def fit(receipts, all_training, names):
    history, trail, visited = learn(receipts)
    chosen = history[-1]
    safe, _, attempts = learn(receipts, protect=True)
    freq = [p for p, _ in opportunities(receipts).most_common()]
    # Tune the competing tier counts on the same three-budget training utility.
    def select(group):
        options = []
        for i in range(1, min(12, len(freq))+1):
            p = ((True, tuple(freq[:i])),) if group else tuple((True, (a,)) for a in freq[:i])
            options.append(score(receipts, p))
        return max(options, key=lambda x: x.utility)

    # A negative control: keep the number of successes, shuffle attribution
    # among all eligible jobs in the training cohort. Use the same search.
    pool = list(all_training)
    random.Random(17).shuffle(pool)
    shuffled, _, _ = learn(pool[:len(receipts)])
    raw_program = [[recent, [list(names[p]) for p in paths]] for recent, paths in chosen.program]
    effects = [{"source": list(names[p]), "at_birth_and_final": vs}
               for p, vs in genealogy(receipts, history).items()]
    return ({"recency": history[0], "shared": select(True), "separate": select(False),
             "revised": chosen, "protected": safe[-1], "shuffled": shuffled[-1]},
            dict(learned=raw_program, revisions=trail, evaluated=visited,
                 protected_evaluated=attempts, effects=effects))


def run_cold(probe, receipt, config, caps, verify=True):
    """Serialize writer and reader, actually discard the tail and read blind."""
    program = encode_program(config.program)
    reader = write_decoder(config.reader)
    header = bytes([len(program)//5, len(reader)//6])
    rules = load_program(program)
    decoder = read_decoder(reader)
    size = len(header+program+reader)+1
    marks = receipt.resolve(rules)
    results = {}
    for budget in caps:
        bank = Bank(rules, budget-size)
        for t, (p, value) in enumerate(probe.stream):
            bank.put(p, value)
            if t % 64 == 63:
                bank = Bank.restore(rules, budget-size, bank.dump())
        payload = bank.dump()
        bank = Bank.restore(rules, budget-size, payload)
        rows, sizes = {}, Counter()
        for tier, x in bank.cells:
            rows[tier, sizes[tier]] = x
            sizes[tier] += 1
        copy = set(rows.values())
        kept = sum(v in copy for _, v in probe.demand)
        hits = sum(rows.get(decoder.get(d[0], decoder.get(d[1]))) == v for d, v in probe.demand)
        if verify:
            if len(payload)+size-1 > budget:
                raise AssertionError("overspent")
            for ((_, v), (_, index)) in zip(probe.demand, receipt.slots, strict=True):
                width, tier, local = marks[index]
                if (v in copy) != (width <= budget-size):
                    raise AssertionError("coverage mismatch")
                if v in copy and rows.get((tier, local)) != v:
                    raise AssertionError("address mismatch")
            if hits != correct(receipt.slots, marks, decoder, budget-size):
                raise AssertionError("reader mismatch")
        count = len(probe.demand)
        results[budget] = dict(jobs=1, fields=count, available=kept,
                               filled=hits, all_available=int(count == kept),
                               all_filled=int(count == hits), policy_bytes=size,
                               actual_bytes=len(payload)+size-1)
    return results


def shortened_operator(receipt, config, hist, budgets):
    """Compare exact addresses with inclusion-exclusion truncated at order 1/2."""
    policy = state(config.program)
    true = receipt.resolve(policy, diagnostics=hist)
    counts = Counter(targets=len(true))
    for k in (1, 2):
        short = receipt.resolve(policy, depth=k)
        counts[f"order{k}_address_errors"] += sum(a != b for a, b in zip(short, true))
        for budget in budgets:
            capacity = budget-3-5*len(policy)-6*len(config.reader)
            counts[f"order{k}_threshold_errors"] += sum(
                (a[0] <= capacity) != (b[0] <= capacity) for a, b in zip(short, true))
    return counts


def fold(hold, names, source):
    train = []
    all_train = []
    stats = Counter()
    for model, p in source:
        if not p or p.fold == hold or model != "gpt-4o":
            continue
        packet = issue(p.stream, p.demand).packet()
        sealed = Receipt.unpack(packet)
        all_train.append(sealed)
        if p.success:
            train.append(sealed)
            stats.update(dict(sealed_bytes=len(packet), stream_bytes=len(compact((p.stream, p.demand))),
                              positive=1, uncompressed_occurrences=len(p.stream)))
    configs, metadata = fit(train, all_train, names)
    metadata.update(training=dict(stats), n_train=len(all_train),
                    code={k: 3+5*len(state(c.program))+6*len(c.reader) for k, c in configs.items()})
    records_out = []
    for model, p in source:
        if not p or p.fold != hold:
            continue
        seal = issue(p.stream, p.demand)
        measurements = {k: run_cold(p, seal, cfg, LIMITS) for k, cfg in configs.items()}
        histogram = Counter()
        truncated = shortened_operator(seal, configs["revised"], histogram, LIMITS)
        records_out.append((model, p.success, p.gap, measurements, histogram, truncated))
    return metadata, records_out


def aggregate(rows):
    by_cap = {}
    hist, truncated = Counter(), Counter()
    for _, _, _, _, h, v in rows:
        hist.update(h)
        truncated.update(v)
    for b in LIMITS:
        metrics = {}
        for _, _, _, out, _, _ in rows:
            control = out["separate"][b]
            for name, result in out.items():
                x = result[b]
                acc = metrics.setdefault(name, Counter())
                acc.update(x)
                for k in ("all_filled", "all_available"):
                    acc[k+"_gains"] += int(x[k] > control[k])
                    acc[k+"_losses"] += int(x[k] < control[k])
        by_cap[b] = metrics
    return dict(jobs=len(rows), by_cap=by_cap, interaction=hist, truncation=truncated)


def run(root):
    result = {}
    for domain in ("retail", "airline"):
        names = {}
        data = list(records(root, domain, names))
        jobs, meta = [], []
        for hold in (0, 1):
            detail, measured = fold(hold, names, data)
            jobs.extend(measured)
            meta.append(detail)
        secondary = [r for r in jobs if r[0] != "gpt-4o" and r[1]]
        result[domain] = dict(raw=len(data), eligible=len(jobs), folds=meta,
                              primary=aggregate(secondary),
                              gap10=aggregate([r for r in secondary if r[2] >= 10]),
                              same_model=aggregate([r for r in jobs if r[0] == "gpt-4o" and r[1]]),
                              failed_reproduction=aggregate([r for r in jobs if not r[1]]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().tau), ensure_ascii=False, sort_keys=True, indent=2))
