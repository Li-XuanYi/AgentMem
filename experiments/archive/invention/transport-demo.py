"""One-query settlement on a live SQLite OCR bank. Only the Python stdlib is needed.

Run with python -X utf8 transport-demo.py [path/to/sklearn/datasets/data/digits.csv.gz].
The offline replay harness is never passed to fit(), Monitor or choose().
"""
import gzip
import itertools
import json
import math
import sqlite3
import statistics
import struct
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random

N, K = 10, 6
I = tuple(range(N))
STREAMS, REPEATS = 5, 8
ALPHA = F(K, N)
D = F(K, 2 * N - K - 2)
RISK = 1 / (ALPHA + (1 - ALPHA) * D**2)
REST = F(N - 1, 2 * N - K - 2)
ARMS = ("execute", "signed", "ipw")


# --- Learner and deployed monitor. Inputs are opaque observations, never SQL. ---

class Refuse(Exception):
    pass


def match(before, after):
    """Align two sets of black-box effects by exact observation equality."""
    candidates = {}
    for action, outcome in after.items():
        candidates.setdefault(outcome, []).append(action)
    mapping = []
    for outcome in before:
        options = candidates.get(outcome, [])
        if len(options) != 1:
            raise Refuse("missing or ambiguous current program")
        mapping.append(options[0])
    if len(set(mapping)) != N:
        raise Refuse("non-injective transport")
    return tuple(mapping)


def fit(probes, advertised_events):
    """Empty-word alignment gives a decoder. One-event alignments give transitions."""
    decoder = None
    transitions = {}
    for direct_old, direct_menu, event, old_then_step, step_then_menu in probes:
        code = match(direct_old, direct_menu)
        if decoder is None:
            decoder = code
        if decoder != code:
            raise Refuse("unstable decoder")
        outcome = match(old_then_step, step_then_menu)
        if set(outcome) != set(decoder):
            raise Refuse("transport escapes the calibrated programs")
        action = tuple(decoder.index(handle) for handle in outcome)
        if transitions.setdefault(event, action) != action:
            raise Refuse("observation does not identify a unique transition")
    if set(transitions) != set(advertised_events):
        raise Refuse("incomplete event coverage")
    return decoder, transitions


class Monitor:
    __slots__ = ("locations",)

    def __init__(self, public):
        self.locations = public

    def update(self, event, transitions):
        if event not in transitions:
            raise Refuse("uncalibrated event or tool version")
        move = transitions[event]
        self.locations = tuple(move[i] for i in self.locations)


def lottery(arm, public, locations, eligible):
    """Triples are probability mass, current positions to sample uniformly, weight."""
    hit = tuple(j for i, j in zip(public, locations) if i in eligible)
    if arm == "execute":
        return [(F(1), hit or tuple(j for j in I if j not in locations), F(1))]
    if arm == "ipw":
        # Spend one call even on misses to equalize the query budget.
        return [(F(1), locations, 1 / ALPHA if hit else F(0))]
    if arm != "signed":
        raise ValueError(arm)
    if hit:
        return [(F(1), locations, RISK)]
    rest = tuple(j for j in I if j not in locations)
    return [(REST, rest, RISK * D), (1 - REST, locations, -RISK * D)]


def choose(arm, public, monitor, eligible, decoder, rng):
    options = lottery(arm, public, monitor.locations, eligible)
    prob = options[0][0]
    _, group, weight = options[int(rng.randrange(prob.denominator) >= prob.numerator)]
    return decoder[rng.choice(group)], float(weight)


def deploy(learned, arm, event_stream, request, ask, seed):
    """A single deployment. The sink accepts at most one query."""
    decoder, transitions = learned
    rng = Random(seed)
    public = tuple(sorted(rng.sample(I, N - K if arm == "execute" else 1)))
    monitor = Monitor(public)
    for event in event_stream:
        monitor.update(event, transitions)
    eligible = request()
    handle, weight = choose(arm, public, monitor, eligible, decoder, rng)
    return weight * ask(handle)


# --- Controlled tool. Only the tool knows its implementation and opaque handles. ---

COUNTS = struct.Struct("<10H")
READ = "select pos, center, votes, serve from bank order by pos"


def load():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        suffix = "sklearn/datasets/data/digits.csv.gz"
        roots = [Path(p) for p in sys.path]
        path = next((r / suffix for r in roots if (r / suffix).is_file()), None)
        if path is None:
            raise SystemExit("Supply the path to sklearn/datasets/data/digits.csv.gz.")
    with gzip.open(path, "rt", encoding="ascii") as f:
        raw = [bytes(map(int, line.split(","))) for line in f]
    assert len(raw) == 1797 and all(len(row) == 65 for row in raw)
    rows = [(row[:-1], row[-1]) for row in raw]
    Random(7103).shuffle(rows)

    def take_each(count):
        selected = []
        for digit in I:
            for _ in range(count):
                idx = next(i for i, row in enumerate(rows) if row[1] == digit)
                selected.append(rows.pop(idx))
        return selected

    calibration, startup = take_each(10), take_each(3)
    return calibration, startup, rows[:1200], [rows[i:i + 72] for i in range(1200, 1416, 72)], rows[1416:]


def boot(data, seed):
    bank = []
    for label in I:
        group = [x for x, y in data if y == label]
        Random(seed * N + label).shuffle(group)
        center = bytes(sum(v) // 3 for v in zip(*group[:3]))
        votes = COUNTS.pack(*(3 * (i == label) for i in I))
        bank.append((center, votes, 1))
    Random(seed).shuffle(bank)
    return tuple((pos, *row) for pos, row in enumerate(bank))


def session(state):
    db = sqlite3.connect(":memory:")
    db.execute("create table bank(pos integer, center blob, votes blob, serve integer)")
    db.executemany("insert into bank values (?,?,?,?)", state)
    return db


def read(db):
    return tuple(db.execute(READ))


def old(db, index):
    db.execute("update bank set serve=0 where pos=?", (index,))


def opaque_menu():
    programs = [(f"update bank set {effect} where pos=?", (i,))
                for effect in ("serve=0", "votes=zeroblob(20)", "center=zeroblob(64)") for i in I]
    Random(509).shuffle(programs)
    return dict(enumerate(programs, 101))


MENU = opaque_menu()
TOKENS = tuple(Random(211).sample(range(500, 1000), N))


def nearest(state, pixels, serving):
    choices = (row for row in state if row[3] or not serving)
    return min(choices, key=lambda row: math.dist(pixels, row[1]))


def step(db, item, contract):
    x, y = item
    pos, center, counts, _ = nearest(read(db), x, contract == "feedback")
    center = bytes((3 * a + b + 2) // 4 for a, b in zip(center, x))
    votes = list(COUNTS.unpack(counts))
    votes[y] += 1
    db.execute("update bank set center=?, votes=? where pos=?", (center, COUNTS.pack(*votes), pos))
    db.execute("update bank set pos=case when pos=? then 0 else pos+1 end where pos<=?", (pos, pos))
    if contract == "erase":
        db.execute("update bank set serve=1 where pos=0")
    return contract, TOKENS[pos]


def predict(state, pixels):
    votes = COUNTS.unpack(nearest(state, pixels, True)[2])
    return max(I, key=votes.__getitem__)


def probe(state, item, contract):
    """Generate raw observations in separate calibration databases."""
    db = session(state)

    def forks(after):
        left, right = [], {}
        for i in I:
            db.execute("savepoint probe")
            old(db, i)
            if after:
                step(db, item, contract)
            left.append(read(db))
            db.execute("rollback to probe")
            db.execute("release probe")
        event = step(db, item, contract) if after else None
        for handle, sql in MENU.items():
            db.execute("savepoint probe")
            db.execute(*sql)
            right[handle] = read(db)
            db.execute("rollback to probe")
            db.execute("release probe")
        return left, right, event

    a, b, _ = forks(False)
    c, d, e = forks(True)
    db.close()
    return a, b, e, c, d


def calibrate(data, contract):
    packets = []
    for seed in (61, 62, 63):
        state = boot(data, seed)
        for i in I:
            # Trigger one naturally routed image per advertised event.
            item = next(item for item in data if nearest(state, item[0], False)[0] == i)
            packets.append(probe(state, item, contract))
    return fit(packets, [(contract, token) for token in TOKENS])


def delayed_panel(startup, panel):
    """External owner releases only the six startup indices with fewest correct wins."""
    wins = Counter()
    for x, y in panel:
        pos, _, votes, _ = nearest(startup, x, True)
        if COUNTS.unpack(votes)[y] > 0:
            wins[pos] += 1
    return tuple(sorted(sorted(I, key=lambda i: (wins[i], i))[:K]))


def one_call(db, handle, item):
    """Offline harness gives each independent deployment an isolated snapshot."""
    db.execute("savepoint trial")
    try:
        db.execute(*MENU[handle])
        return 1 if predict(read(db), item[0]) == item[1] else -1
    finally:
        db.execute("rollback to trial")
        db.execute("release trial")


# --- Offline harness. Reruns, private truth tables and diagnostics stay here. ---

def replay(start, stream, contract, index=None):
    db = session(start)
    if index is not None:
        old(db, index)
    for item in stream:
        step(db, item, contract)
    state = read(db)
    db.close()
    return state


def current(state, handle):
    db = session(state)
    db.execute(*MENU[handle])
    out = read(db)
    db.close()
    return out


def audit_laws(monitors, decoder, inverse):
    """Rational audit for all 210 late subsets on physical old/current alignments."""
    for group in itertools.combinations(I, K):
        for arm in ARMS:
            public_set = monitors[arm == "execute"]
            coeff = [F(0)] * N
            risk = F(0)
            for public, mon in public_set.items():
                for mass, support, w in lottery(arm, public, mon.locations, group):
                    term = mass * w / (len(public_set) * len(support))
                    for j in support:
                        coeff[inverse[decoder[j]]] += term
                    risk += mass * w**2 / len(public_set)
            assert coeff == [F(int(i in group), K) for i in I]
            assert risk == {"execute": F(1), "ipw": 1 / ALPHA, "signed": RISK}[arm]


def strict_run(start, stream, panel, test, learned, arm, contract, report_as=None):
    """No snapshot reset and no replay. One new live SQLite session per run."""
    db = session(start)
    issued, calls = [], []

    def events():
        for item in stream:
            version, symbol = step(db, item, contract)
            yield report_as or version, symbol

    def release():
        issued.append(True)
        return delayed_panel(start, panel)

    def ask(handle):
        if calls or not issued:
            raise RuntimeError("query limit or timing violation")
        calls.append(handle)
        db.execute(*MENU[handle])
        return 1 if predict(read(db), test[0]) == test[1] else -1

    try:
        score = deploy(learned, arm, events(), release, ask, 1290)
        return dict(calls=len(calls), requests=len(issued), estimate=score, handle=calls[0])
    except Refuse as e:
        return dict(calls=len(calls), requests=len(issued), refused=str(e))
    finally:
        db.close()


def faults(start, stream, panel, test, data, learned):
    out = {}
    for contract in ("feedback", "erase"):
        try:
            calibrate(data, contract)
        except Refuse as e:
            reason = str(e)
        else:
            raise AssertionError("invalid calibration accepted")
        gate = strict_run(start, stream, panel, test, learned, "execute", contract)
        assert "refused" in gate and not gate["calls"]
        spoof = strict_run(start, stream, panel, test, learned, "execute", contract, report_as="v1")
        assert spoof["calls"] == 1
        plain = replay(start, stream, contract)
        menu_states = {current(plain, h) for h in MENU}
        old_states = [replay(start, stream, contract, i) for i in I]
        mismatches = sum(state not in menu_states for state in old_states)
        assert mismatches > 0
        out[contract] = dict(calibration_refusal=reason, version_gate=gate, silent_drift=spoof,
                             old_states_unreachable_in_full_menu=mismatches, distinct_old_states=len(set(old_states)))
    return out


def trial(seed, learned, startup, stream, panels, tests, records):
    decoder, transitions = learned
    start = boot(startup, seed)
    items = list(stream)
    Random(3990 + seed).shuffle(items)
    # Batch identical public choices across independent replications. No monitor
    # reads another monitor, and each choice is committed before the stream.
    monitors = [{p: Monitor(p) for p in itertools.combinations(I, size)} for size in (1, N - K)]
    public_sets = [tuple(m) for m in monitors]
    commit = Random(45000 + seed)
    plans = [(commit.choice(public_sets[0]), commit.choice(public_sets[1]))
             for _ in range(len(panels) * len(tests) * REPEATS)]
    db = session(start)
    events = Counter()
    for item in items:
        event = step(db, item, "v1")
        events[event[1]] += 1
        for pool in monitors:
            for mon in pool.values():
                mon.update(event, transitions)

    # The one-shot choices and responses are finalized BEFORE any oracle rerun.
    requests = [delayed_panel(start, panel) for panel in panels]
    outcomes = []
    rng = Random(7890 + seed)
    for group in requests:
        for t, test in enumerate(tests):
            for _ in range(REPEATS):
                plan = plans[len(outcomes)]
                results = {}
                for arm in ARMS:
                    which = int(arm == "execute")
                    public = plan[which]
                    handle, w = choose(arm, public, monitors[which][public], group, decoder, rng)
                    results[arm] = (handle, w, one_call(db, handle, test))
                outcomes.append((group, t, results))
    final = read(db)
    db.close()

    # Independent verifier runs the physical intervention at the beginning, then
    # reroutes ALL images. No replay uses logged training decisions.
    past = [replay(start, items, "v1", i) for i in I]
    now = {handle: current(final, handle) for handle in decoder}
    assert len(set(past)) == N and set(past) == set(now.values())
    inverse = {h: past.index(s) for h, s in now.items()}
    for i in I:
        pos, = monitors[0][(i,)].locations
        assert past[i] == now[decoder[pos]]
    audit_laws(monitors, decoder, inverse)
    old_predictions = [[predict(s, x) for x, _ in tests] for s in past]
    old_rewards = [[1 if p == y else -1 for p, (_, y) in zip(predictions, tests)]
                   for predictions in old_predictions]
    frozen_errors = sum(a != b for i in I for a, b in zip(old_predictions[i], old_predictions[inverse[decoder[i]]]))
    changed = sum(len(set(ys)) > 1 for ys in zip(*old_rewards))
    assert changed > 0
    for group, t, results in outcomes:
        target = sum(old_rewards[i][t] for i in group) / K
        for arm, (handle, w, y) in results.items():
            source = inverse[handle]
            assert y == old_rewards[source][t]
            legal = source in group
            assert arm != "execute" or legal
            records[arm].append((w * y, target, legal, w))
    return dict(seed=seed, hits=events, late_sets=requests, test_images_with_variable_correctness=changed,
                frozen_wrong_states=sum(inverse[decoder[i]] != i for i in I),
                frozen_wrong_predictions=frozen_errors, trials_per_arm=len(outcomes))


def summarize(rows):
    estimates, truth, legal, weights = zip(*rows)
    diffs = [a - b for a, b in zip(estimates, truth)]
    return dict(calls=len(rows), mean=statistics.mean(estimates), target=statistics.mean(truth),
                bias=statistics.mean(diffs), conditional_mc_se=statistics.stdev(diffs) / math.sqrt(len(rows)),
                second_moment=statistics.mean(x * x for x in estimates),
                mse=statistics.mean(d * d for d in diffs), out_of_set=legal.count(False),
                negative_weights=sum(w < 0 for w in weights), zero_weights=weights.count(0))


def main():
    calibration, startup, stream, panels, tests = load()
    learned = calibrate(calibration, "v1")
    report = dict(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version, n=N, k=K,
                  split=[len(calibration), len(startup), len(stream), [len(p) for p in panels], len(tests)],
                  calibration=dict(packets=3 * N, menu_size=len(MENU), decoder=learned[0],
                                   updates={e[1]: perm for e, perm in learned[1].items()}))
    records = {arm: [] for arm in ARMS}
    report["streams"] = [trial(seed, learned, startup, stream, panels, tests, records)
                         for seed in range(STREAMS)]
    report["results"] = {arm: summarize(rows) for arm, rows in records.items()}
    report["checked"] = dict(all_subset_laws_per_arm=STREAMS * math.comb(N, K), exact_physical_states=N * STREAMS,
                             one_shot_rewards=sum(map(len, records.values())), mismatches=0,
                             signed_risk=str(RISK), ipw_risk=str(1 / ALPHA))
    start = boot(startup, 0)
    report["single_deployments"] = {arm: strict_run(start, stream, panels[0], tests[0], learned, arm, "v1")
                                    for arm in ARMS}
    assert all(r["calls"] == 1 for r in report["single_deployments"].values())
    report["faults"] = faults(start, stream, panels[0], tests[0], calibration, learned)
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Run without -O.")
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("results", "checked", "faults")}, indent=2))


if __name__ == "__main__":
    main()
