"""Equal-query controls, real tool replay and the raw JSON robustness check."""

from collections import Counter, defaultdict
import json

from . import blinding as raw
from .learn import Trials, fit
from .retail_env import build
from .search import compare, Table, run_wire, order_jobs, difference, accuracy


# Anonymous tokens. No program receives the key associating a code with a field.
CODES = (24, 40, 86, 94, 31, 189, 85, 213, 15, 105, 152, 143)


def events(row):
    return tuple(CODES[2*i+int(x > 0)] for i, x in enumerate(row["obs"]))


def load_table(buf):
    _, state, n, k = buf[:4]
    assert state == 0 and len(buf) == 4+k+n*k+n
    return Table(buf[4:4+k], [buf[4+k+i*k:4+k+(i+1)*k] for i in range(n)],
                 [x-256 if x > 127 else x for x in buf[-n:]])


def score(rows, signs):
    assert len(signs) == len(rows)
    result = Counter(hits=0., omitted=0., duplicate_attempts=0., wrong_withdrawal=0.,
                     fixed=0., regressed=0., undecided=0)
    for r, s in zip(rows, signs):
        result["undecided"] += int(not s)
        # Relative to checking just the current order, submit unless accepted.
        reference = r["rewards"][int(r["obs"][-1] < 0)]
        for a, p in enumerate(((1-s)/2, (1+s)/2)):
            result["hits"] += r["rewards"][a]*p
            result["fixed"] += p*max(0, r["rewards"][a]-reference)
            result["regressed"] += p*max(0, reference-r["rewards"][a])
            for key in ("omitted", "duplicate_attempts", "wrong_withdrawal"):
                result[key] += r["outcome"][a][key]*p
    return dict(result)


def probe_text(train, test, seed, bits):
    multiplier = 257+seed*2
    bank = raw.Bank(train, multiplier, seed)
    # Equal screening draws per round: 64*1984 = (64+3*2*10)*1024.
    rules, audits = raw.discover(bank.query, final=bits, screen=1984 if bits == 6 else 1024)
    wire = raw.encode(multiplier, rules)
    predicted = [raw.predict(wire, r["frames"], 31) for r in test]
    assert predicted == [raw.evaluate(raw.tokens(r["frames"], multiplier), rules) for r in test]
    assert predicted == [raw.predict(wire, r["frames"], 1) for r in test]
    assert len(wire) <= 512
    return dict(samples=bank.samples, queries=bank.queries, audits=audits,
                bytes=len(wire), metrics=score(test, predicted))


def retail(rows, seeds):
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert not {r["task"] for r in train} & {r["task"] for r in test}
    groups = defaultdict(lambda: [0, 0])
    for r in test:
        for i, y in enumerate(r["rewards"]):
            groups[r["obs"]][i] += y
    best = sum(max(pair) for pair in groups.values())
    ledger = [-1 if any(r["obs"][i] > 0 for i in (0, 3, 5)) else 1 for r in test]
    baseline = score(test, ledger)
    assert best == baseline["hits"]
    current = score(test, [-r["obs"][-1] for r in test])
    jobs = [(events(r), r["rewards"]) for r in train]
    alphabet = sorted(CODES)
    results = []
    for seed in range(seeds):
        tables = compare(alphabet, jobs, seed)
        for mode, case in tables.items():
            program = load_table(case["program"])
            predictions = [run_wire(program, events(r)) for r in test]
            assert predictions == [program.run(events(r)) for r in test]
            case["metrics"] = score(test, predictions)
            assert max(case["bytes"], case["max_test_bytes"]) <= 512
        results.append(dict(tables=tables, coarse=probe_text(train, test, seed, 6),
                            refined=probe_text(train, test, seed, 16)))
    return dict(training=len(train), testing=len(test), unique_obs=len(groups),
                conflict_groups=sum(min(v)>0 for v in groups.values()),
                observable_ceiling=best, ledger=baseline, current_only=current,
                test_text_bytes=sum(len(f) for r in test for f in r["frames"]), runs=results)


def order(seed):
    jobs = order_jobs()
    results = compare(range(4), jobs, seed)
    # Remove all switching from the learned program. An independent trial
    # audits the incremental benefit of this specific internal switch.
    program = load_table(results["grow"]["program"])
    test = difference(program, program.drop(2))
    audit = Trials(jobs, seed+65536).query(test, 4096)
    gap = accuracy(program, jobs)-accuracy(program.drop(2), jobs)
    buffered = [((x,)+(254,)*4096+(y,)+(254,)*4096+(z,), v)
                for (x, y, z), v in jobs]
    resumed = [run_wire(program, w) for w, _ in buffered]
    assert resumed == [program.run(w) for w, _ in jobs]
    return dict(programs=results, switch_effect=gap, audit=audit, audit_samples=4096,
                audit_bytes=len(test.pack()), padded_length=len(buffered[0][0]),
                padded_accuracy=accuracy(program, buffered))


def triggers():
    # A restricted, more expensive search control. The learner takes only
    # the alphabet and scalar terminal measurements for a proposed edit.
    sampler = Trials(order_jobs(), 0)
    machine, history = fit(range(4), sampler.query)
    return dict(samples=sampler.samples, score=accuracy(machine, order_jobs()),
                states=len(machine.moves), bytes=len(machine.pack()), history=history)


def run(seeds=10):
    return dict(seeds=seeds, order=[order(i) for i in range(seeds)],
                subsequence_control=triggers(), retail=retail(build(raw=True), seeds))


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
