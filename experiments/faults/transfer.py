"""Archive formation, then independent one-bit monitoring on later tasks."""

from itertools import product
from math import ceil, log
from random import Random
from pathlib import Path
import argparse
import json

from .archive import synthesize, unpack, run, point, symmetric, controllers


class Lab:
    # This object belongs to the task generator. The learner receives a callable.
    def __init__(self, seed, k):
        rng = Random(seed)
        self.k = k
        # A hidden comparison of two 3-bit reports. For four classes use
        # several different unnamed 1-dimensional equivalence kernels.
        kernel = rng.choice([3, 5, 6, 7]) if k == 4 else 0
        codes = {}
        self.secret = []
        for a in range(8):
            for b in range(8):
                z = a ^ b
                u = min(z, z ^ kernel)
                self.secret.append(codes.setdefault(u, len(codes)))
        self.keys = rng.sample(range(k), k)
        self.moves = [rng.sample(range(k), k) for _ in range(2)]
        self.moves.append([rng.randrange(k) for _ in range(k)])
        self.rng = Random(seed+1000000)
        self.jobs = 0

    def read(self, s, q):
        return int(s == 0) if q == 0 else (self.keys[s] >> (q-1)) & 1

    def receipt(self, gates, op, query, scramble=False):
        # No word, noisy score, random seed or archive address reaches the caller.
        self.jobs += 1
        i = self.rng.randrange(64)
        action = run(gates, unpack(i, 6))
        state = self.secret[self.rng.randrange(64) if scramble else i]
        if op is not None:
            state = self.moves[op][state]
        return action, int(action == self.read(state, query))


def form(d, receipt):
    n = 4**d
    hits = []
    for word in range(n):
        gates = point(unpack(word, 2*d))
        for _ in range(n*100):
            active, success = receipt(gates, None, 0)
            if active:
                hits.append(success)
                break
        else:
            raise ValueError("uncovered formation cell")
    return synthesize(d, hits)


def infer(bank, receipt, queries, operations, seed, risk=.01, scramble=False):
    """For each command and late question, audit each old state in expectation.

    The learned dictionary is orthogonal in the tight case. Inactive states
    and unobserved ground truth never enter the estimator.
    """
    if bank.mode != "tight":
        raise ValueError("orthogonal recovery requires the tight bank")
    rng = Random(seed)
    k = bank.size
    cells = (operations+1)*queries*k
    reps = ceil(2*k*k*log(2*cells/risk))
    tables = []
    minimum = float("inf")
    for op in [None]+list(range(operations)):
        result = [[] for _ in range(k)]
        for q in range(queries):
            scores = [0]*k
            for _ in range(reps):
                i = rng.randrange(k)
                bit, ok = receipt(bank.probes[i], op, q, scramble)
                # score uses the terminal success only. The predicted sign
                # cancels the bit used to reconstruct the hidden label.
                for s, sign in enumerate(bank.values[i]):
                    scores[s] += sign*(2*ok-1)
            for s, item in enumerate(scores):
                minimum = min(minimum, abs(k*item/reps))
                result[s].append(int(item < 0))
        tables.append(tuple(map(tuple, result)))
    reads = tables[0]
    payload = dict(repetitions=reps, jobs=reps*queries*(operations+1),
                   minimum=round(minimum, 6), cells=cells)
    if len(set(reads)) < k or any(sig not in reads for t in tables[1:] for sig in t):
        return dict(payload, reject=True)
    return dict(payload, reject=False, reads=reads,
                rows=[tuple(reads.index(sig) for sig in table) for table in tables[1:]])


def rollout(bank, lab, fit, seed):
    # The code index is all that survives a cut. No bit of a source remains
    # visible to the executing interpreter. The evaluator keeps its own truth.
    assert not fit["reject"]
    pending = list(set(zip(bank.labels, lab.secret)))
    q = len(fit["reads"][0])
    for s, truth in pending:
        assert all(fit["reads"][s][j] == lab.read(truth, j) for j in range(q))
        for i, move in enumerate(lab.moves):
            nxt = fit["rows"][i][s], move[truth]
            if nxt not in pending:
                pending.append(nxt)
    rng = Random(seed)
    correct = 0
    for _ in range(128):
        record = rng.randrange(64)
        s, t = bank.labels[record], lab.secret[record]
        for i in range(1024):
            op = rng.randrange(len(lab.moves))
            s, t = fit["rows"][op][s], lab.moves[op][t]
            if i % 32 == 31:
                s = int.from_bytes(s.to_bytes(1, "little"), "little")
        correct += int(all(fit["reads"][s][j] == lab.read(t, j) for j in range(q)))
    return dict(reachable=len(pending), transitions=len(pending)*len(lab.moves),
                streams=128, length=1024, correct=correct)


def rival(bank, lab, width):
    # Best possible reading under a frozen archival encoding of the raw
    # coordinate differences. The label profiles identify entire states.
    counts = [[0]*bank.size for _ in range(1 << width)]
    for i, s in enumerate(lab.secret):
        x, y = divmod(i, 8)
        counts[(x ^ y) % (1 << width)][s] += 1
    return sum(max(row) for row in counts)


def experiment(k, seed):
    lab = Lab(seed, k)
    bank = form(3, lab.receipt)
    training = lab.jobs
    q = 1+(k-1).bit_length()
    fit = infer(bank, lab.receipt, q, 3, seed+4321)
    ev = rollout(bank, lab, fit, seed+3000)
    alt = infer(bank, lab.receipt, q, 3, seed+4321, scramble=True)
    options = set()
    for label in set(bank.labels):
        # Measurable one-bit tests, identified by their full input tables.
        options.add(tuple(v[label] for v in bank.values))
    old = [int(s == 0) for s in lab.secret]
    pure = [f for f, _ in symmetric(3) if all(len({v for u, v in zip(old, f) if u == c}) == 1
                                           for c in (0, 1))]
    result = dict(k=k, seed=seed, formation=training, audit_jobs=fit["jobs"],
                  scrambled_rejected=alt["reject"], old_tests=len(pure), rank=len(options),
                  old_profile=2*(64//k), fixed_profile=rival(bank, lab, (k-1).bit_length()),
                  profile=64, base_regressions=sum(fit["reads"][s][0] != b
                                                   for b, s in zip(old, bank.labels)), **ev)
    if seed == 31000:
        result.update(gates=bank.probes, groups=bank.labels, fit=fit)
    return result


def study():
    examples = []
    for keys in ((0, 0, 1, 2), (0, 1, 1, 2)):
        labels = tuple(int(i == j) for i, j in product(keys, repeat=2))
        bank = synthesize(2, labels)
        examples.append(dict(classes=keys, mode=bank.mode, size=bank.size,
                             obstruction=bank.obstruction, probes=len(bank.probes)))
    return dict(controllers=len(controllers(6)), symmetric_directions=len(symmetric(3)),
                examples=examples,
                fits=[experiment(k, s) for k in (4, 8) for s in range(31000, 31004)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    report = json.dumps(study(), sort_keys=True, indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(report, encoding="utf8")
    print(report, end="")
