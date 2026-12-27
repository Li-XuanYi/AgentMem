"""Post-review exact scheduling audit with an unrestricted binary 3x3 law."""

import argparse
import json
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random

from .compiler import Machine, apply, candidates
from .design import Atom, Equations, bit, bits, synthesize
from .release import obligations, project
from .study import absorb, credit, task

K, D = 3, 2
N = K**D
ALL = (1 << N)-1


def menu():
    # Every ordered pair has a probe with four decisions and four events.
    atoms = [Atom(1, 1 << x, (x,)) for x in range(K)]
    return tuple(synthesize(K, [atoms[i % K], atoms[i // K]]) for i in range(N))


def model(asked, ones):
    eq = Equations()
    for i in bits(asked):
        eq.add(1 << i, (ones >> i) & 1)
    return Machine(K, D, eq), eq


@lru_cache(None)
def cost(asked, ones):
    m, _ = model(asked, ones)
    return m.size, (m.size+7)//8, m.executable_bits()


def children(asked, ones, i):
    new = asked | (1 << i)
    return (new, ones), (new, ones | (1 << i))


@lru_cache(None)
def optimal(asked, ones):
    """Minimize sum of effective record widths, including this checkpoint."""
    now = cost(asked, ones)[0]
    if asked == ALL:
        return now, None
    return min((now + sum(optimal(*c)[0] for c in children(asked, ones, i))/2, i)
               for i in bits(ALL ^ asked))


def greedy(asked, ones):
    return min(bits(ALL ^ asked),
               key=lambda i: sum(cost(*c)[0] for c in children(asked, ones, i)))


@lru_cache(None)
def mean_cost(asked):
    # All response patterns for this subset, equally likely under the uniform law.
    sums = [0, 0, 0]
    y = asked
    while True:
        sums = [x+z for x, z in zip(sums, cost(asked, y))]
        if not y:
            return tuple(x / 2**asked.bit_count() for x in sums)
        y = (y-1) & asked


@lru_cache(None)
def fixed(asked):
    """Best schedule chosen before any result, not a random straw baseline."""
    now = mean_cost(asked)[0]
    if asked == ALL:
        return now, None
    return min((now+fixed(asked | (1 << i))[0], i) for i in bits(ALL ^ asked))


def random_order():
    # At time t each size-t subset is equally likely.
    out = [[0]*3 for _ in range(N+1)]
    for mask in range(ALL+1):
        q = mask.bit_count()
        for j, z in enumerate(mean_cost(mask)):
            out[q][j] += z
    return [[x/comb(N, i) for x in row] for i, row in enumerate(out)]


def summarize(curve):
    return dict(zip(("bits", "packed_bytes", "shared_program_bits"),
                    (dict(mean_curve=[round(x, 6) for x in values],
                          mean_sum=round(sum(values), 6)) for values in zip(*curve))))


def find_merge(m, eq, test):
    # Look only at prefixes of length <= 1. No access to the answer here.
    offset, direction = project(test, *candidates(K, D, eq))
    for a, b in combinations(((), (0,), (1,), (2,)), 2):
        left, right = m.run(a), m.run(b)
        rows = obligations(m, left, right)
        if len(rows) == 1:
            row, path = rows[0]
            if path and (row >> 1) == direction:
                return (a, b, path, offset ^ (row & 1))
    return None


def encode(asked, ones, adaptive):
    """Serialize a policy over the sorted remaining menu, merging identical tails."""
    remaining = list(bits(ALL ^ asked))
    r = len(remaining)
    if r < 2:
        return ""
    i = optimal(asked, ones)[1] if adaptive else fixed(asked)[1]
    head = format(remaining.index(i), f"0{(r-1).bit_length()}b")
    if r == 2:
        return head
    a, b = children(asked, ones, i)
    left = encode(*a, adaptive)
    if not adaptive:
        return head + left
    right = encode(*b, adaptive)
    return head + ("0"+left if left == right else "1"+left+right)


def parse(code, r, adaptive):
    """Return next rank, two possible suffixes, and unused bits."""
    if r < 2:
        return 0, ("", ""), code
    width = (r-1).bit_length()
    rank, tail = int(code[:width], 2), code[width:]
    split = adaptive and r > 2 and tail[0] == "1"
    if adaptive and r > 2:
        tail = tail[1:]
    _, _, rest = parse(tail, r-1, adaptive)
    left = tail[:len(tail)-len(rest)]
    if not split:
        return rank, (left, left), rest
    _, _, end = parse(rest, r-1, adaptive)
    return rank, (left, rest[:len(rest)-len(end)]), end


def deployment(adaptive):
    # Separate, byte-aligned program, query schedule and record. Two 9-bit
    # posterior masks share three bytes. k,d and the protocol are public.
    code = encode(0, 0, adaptive)
    sums = [0]*(N+1)
    records = [0]*(N+1)
    for truth in range(ALL+1):
        asked = ones = 0
        suffix = code
        for q in range(N+1):
            _, payload, shared = cost(asked, ones)
            sums[q] += 3 + (len(suffix)+7)//8 + (shared+7)//8
            records[q] += payload
            if q < N:
                rank, branches, end = parse(suffix, N-q, adaptive)
                i = list(bits(ALL ^ asked))[rank]
                assert not end
                assert i == (optimal(asked, ones)[1] if adaptive else fixed(asked)[1])
                reply = (truth >> i) & 1
                asked, ones = children(asked, ones, i)[reply]
                suffix = branches[reply]
        assert not suffix
    return dict(schedule_bits=len(code), shared_bytes=[x/(ALL+1) for x in sums],
                shared_sum=sum(sums)/(ALL+1), record_sum=sum(records)/(ALL+1))


def run():
    tests = menu()
    assert all(t.row(K, D) == (0, 0, 1 << i) and t.events == len(t.fragments) == 4
               for i, t in enumerate(tests))
    plans = dict(adaptive=lambda a, y: optimal(a, y)[1],
                 greedy=greedy, fixed=lambda a, y: fixed(a)[1])
    sums = {name: [[0]*3 for _ in range(N+1)] for name in plans}
    found = merged = refused = 0
    example = {}
    for truth in range(ALL+1):
        # Couple every job across schedules. Only the selected response is visible.
        receipts = [task(K, D, truth, t, Random(280000+N*truth+i)) for i, t in enumerate(tests)]
        for i, (test, transcript) in enumerate(zip(tests, receipts)):
            eq = Equations()
            absorb(eq, K, D, test, transcript)
            assert eq.pivots == {i: (1 << i, bit(truth, 1 << i))}
        for name, choose in plans.items():
            asked = ones = 0
            for q in range(N+1):
                for j, val in enumerate(cost(asked, ones)):
                    sums[name][q][j] += val
                if q == N:
                    break
                i = choose(asked, ones)
                assert not asked & (1 << i)
                if name == "adaptive":
                    m, eq = model(asked, ones)
                    pair = find_merge(m, eq, tests[i])
                reply = credit(receipts[i])
                if name == "adaptive" and pair:
                    found += 1
                    a, b, path, accept = pair
                    for response in (0, 1):
                        new, _ = model(*children(asked, ones, i)[response])
                        update = m.migration_to(new)
                        left, right = [apply(update, m.run(p)) for p in (a, b)]
                        assert (left == right) == (response == accept)
                        if response != accept:
                            assert bit(new.outputs[0], new.run(path, left ^ right))
                    if reply == accept:
                        merged += 1
                    else:
                        refused += 1
                    example.setdefault("merge" if reply == accept else "refusal",
                                       dict(asked=asked, ones=ones, index=i, reply=reply,
                                            first=a, second=b, suffix=path, accept=accept))
                asked |= 1 << i
                ones |= reply << i
            assert ones == truth
    curves = {name: summarize([[x/(ALL+1) for x in row] for row in curve])
              for name, curve in sums.items()}
    curves["uniform"] = summarize(random_order())
    assert curves["adaptive"]["bits"]["mean_sum"] == round(optimal(0, 0)[0], 6)
    assert curves["fixed"]["bits"]["mean_sum"] == round(fixed(0)[0], 6)
    charges = {name: deployment(name == "adaptive") for name in ("adaptive", "fixed")}
    a, f = charges.values()
    gap = a["shared_sum"] - f["shared_sum"]
    saving = f["record_sum"] - a["record_sum"]
    assert gap > 0 and saving > 0
    charges["strict_break_even_records"] = int(gap // saving) + 1
    return dict(worlds=ALL+1, candidate_sets=cost.cache_info().currsize, jobs=N,
                decisions=4*N, controlled_events=4*N, hidden_events=32*N,
                schedules=curves, deployment=charges,
                adaptive_pair_audit=dict(eligible=found, merged=merged,
                refused=refused, examples=example))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    result = json.dumps(run(), indent=2)+"\n"
    if parser.parse_args().save:
        Path(__file__).with_suffix(".json").write_text(result, encoding="utf-8")
    print(result, end="")
