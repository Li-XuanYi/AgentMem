"""Long hidden corrections, exact capacity controls and independent terminal rewards."""

import json
import random
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

from .compiler import compile_rule, observers, selectors
from .learn import Machine, learn
from .split import certify_filters, read, split
from .sql_fixture import score


# Neither predicates nor route names are passed to the learner.
EVENTS = tuple(product((1, 0, 2), repeat=2))


def routes(path):
    return int(any(all(EVENTS[x][k] == bit for x, bit in path) for k in range(2)))


def chain(path):
    prev = 0
    for x, bit in path:
        if bit != prev ^ x:
            return 0
        prev = x
    return 1


def db(path):
    return score("".join("abc"[x] for x, bit in path if bit))


def inventory(m):
    return {"states": len(m.move), "trials": m.trials, "tests": m.tests,
            "transition": m.move, "terminal": m.reward}


def width(v):
    return (v - 1).bit_length()


def footprint(data):
    return len(json.dumps(data, separators=(",", ":")).encode())


def run_sql(m, prog, n=256, batches=20):
    # Both worlds differ at a single position. Each challenge appears with all
    # four hidden answer pairs. The reader is told which late edits apply.
    rng = random.Random(941)
    factual = next(observers(m, next(selectors(m, "actual")), None))
    hits = Counter()
    probes = 0
    for _ in range(batches):
        twins = []
        for lane in range(2):
            prefix = [rng.randrange(2) for _ in range(n - 4)]
            cut = rng.randrange(1, n - 20)
            mask = tuple(int(j <= cut or j >= n - 2) for j in range(n))
            records = []
            for pivot in (0, 1):
                prefix[cut] = pivot
                w = tuple(prefix + [0, 0, 2, 2])
                # Persist and reload every 16 handles. The input cursor belongs
                # to the evaluator, not to the reader.
                memory = (0, ())
                for i in range(0, n, 16):
                    memory = prog.encode(w[i:i + 16], memory)
                    q, cells = memory
                    memory = int(q), tuple(bytes(cells))
                truth = db(tuple(zip(w, mask)))
                prediction = prog.decode(m, memory, mask)
                assert len(prediction) == 1
                raw = m.reward[m.run(zip(w, mask))]
                records.append((truth, m.reward[next(iter(prediction))],
                                raw, factual.encode(w), w[-16:]))
                probes += 1
            assert records[0][0] != records[1][0]
            assert records[0][3:] == records[1][3:]
            twins.append(records)
        for a, b in product(*twins):
            truth = a[0], b[0]
            for name, pred in (("compiled", (a[1], b[1])), ("direct", (a[2], b[2])),
                               ("factual_keep", (1, 1))):
                hits[name + "_pairs"] += pred == truth
                hits[name + "_items"] += sum(t == p for t, p in zip(truth, pred))
                hits[name + "_new_errors"] += sum(t == 1 and p != t for t, p in zip(truth, pred))
    return dict(slots_per_order=n, reloads_per_order=n // 16,
                pairs=4 * batches, items=8 * batches, sqlite_unique_cases=probes,
                hits=dict(hits), balanced_factual_upper_pairs=batches,
                balanced_factual_upper_items=4 * batches,
                fixed_schedule_bits_per_pair=dict(
                    compiled=2 * (width(3 ** n) + width(len(m.move))),
                    direct=2 * width(3 ** n), byte_cells_in_trial=2 * (1 + n)),
                shared_json_bytes=dict(
                    compiled=footprint([m.move, m.reward, asdict(prog)]),
                    direct=footprint([m.move, m.reward])))


def run_routes(m, team, n=4096):
    rng = random.Random(436)
    length = n - 1
    xs = [EVENTS.index((rng.randrange(2), rng.randrange(2))) for _ in range(length)]
    records = [(0, 0, 0)] * len(team)
    for i in range(0, length, 64):
        records = [c.feed(xs[i:i + 64], rec) for c, rec in zip(team, records)]
    forecasts = []
    for j in (0, 1):
        gate = EVENTS.index((2, 1) if j else (1, 2))
        gated = [c.feed([gate], rec) for c, rec in zip(team, records)]
        assert sum(bits == 0 for _, bits, _ in gated) == 1
        bits = [EVENTS[x][j] for x in xs] + [1]
        for flip in (None, 0, length // 2, length - 1):
            mask = bits.copy()
            if flip is not None:
                mask[flip] ^= 1
            states = read(m, team, gated, mask)
            expected = routes(tuple(zip(xs + [gate], mask)))
            assert len(states) == 1
            forecasts.append(int(m.reward[next(iter(states))] == expected))
    return dict(length=n, channels=len(team), filter_certificate=certify_filters(m, team),
                prefix_batches=(length + 63) // 64, correct=sum(forecasts), probes=len(forecasts),
                nonzero_planes_before=sum(bits != 0 for _, bits, _ in records),
                nonzero_planes_after=1, dense_data_bits_before=2 * length, dense_data_bits_after=n,
                shared_json_bytes=footprint([m.reward, [asdict(c) for c in team]]))


def census():
    totals = Counter()
    for table in product((0, 1), repeat=8):
        if not any(table[:4]):
            continue  # state 1 is unreachable
        m = Machine(tuple(tuple((table[4*q + 2*x], table[4*q + 2*x + 1]) for x in range(2))
                          for q in range(2)), (0, 1), ((),))
        for kind in ("actual", "withdraw", "letter", "state"):
            if compile_rule(m, kind)[0]:
                totals[kind] += 1
                break
        else:
            totals["refuse_binary"] += 1
    return dict(totals)


def main():
    sql, seq, dual = learn(3, db), learn(2, chain), learn(9, routes, 2)
    result = {}
    for key, m in (("sequence", seq), ("sqlite", sql)):
        log = result[key] = inventory(m)
        for kind in ("actual", "withdraw", "letter", "state"):
            p, log[kind] = compile_rule(m, kind)
        if key == "sqlite":
            assert not p
            p, log["ternary"] = compile_rule(m, cap=3)
            log["held_out"] = run_sql(m, p)
        log["program"] = asdict(p)
    team = split(dual)
    result["routes"] = dict(inventory(dual), team=[asdict(c) for c in team],
                            held_out=run_routes(dual, team))
    result["two_state_binary_first_success"] = census()
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["sqlite"]["held_out"], result["routes"]["held_out"],
          result["two_state_binary_first_success"])


if __name__ == "__main__":
    main()
