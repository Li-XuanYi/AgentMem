"""Rerun the frozen no_more_harm baseline and constrain each order separately.

The extra audit can be scored by the collaborator's pinned transition.replay.
Original policies and the archived protect.json remain unchanged.
"""

from collections import Counter, defaultdict
from itertools import chain, product
import json
import os
from pathlib import Path

from experiments.receipts.adapter import classify
from experiments.receipts.replay import Sandbox, requests
from experiments.switches.retail_env import FIXTURES
from experiments.rescue.assays import exposure, replay
from .finite import fit
from .protect import search
from .retail import ACTIONS, STATES, assess, bank, moves


def partitions(n, k):
    """Exactly k nonempty codes, modulo renaming."""
    def extend(seq, used):
        if n-len(seq) < k-used:
            return
        if len(seq) == n:
            yield seq
            return
        for a in range(min(used+1, k)):
            yield from extend(seq+(a,), max(used, a+1))
    yield from extend((), 0)


def harms(state, action):
    # The three error indicators for EACH order stay separate.
    return tuple(int(problem) for s, bit in zip(state, action) for problem in
                 (s == "d" and bit, s == "p" and not bit, s == "w" and bit))


def subset(old, new):
    return all(b <= a for a, b in zip(old, new, strict=True))


def mask_table(rewards):
    masks = {}
    for state, row in rewards.items():
        if sum(row) != 1:
            raise ValueError("single correct plan required for this comparison")
        tests = exposure(ACTIONS, dict(zip(ACTIONS, row)))
        for i, old in enumerate(ACTIONS):
            # Use terminal bits and executable common repairs, no named error.
            by_repair = {k for k, new in enumerate(ACTIONS) if not list(replay(old, new, tests))}
            by_order = {k for k, new in enumerate(ACTIONS)
                        if subset(harms(state, old), harms(state, new))}
            if by_order != by_repair:
                raise AssertionError("order-level protection differs from the learned tests")
            masks[state, i] = by_order
    return masks


def choose(rewards, evidence, direct, k):
    allowed = mask_table(rewards)
    _, old, dec, _ = direct
    train = []
    for state, j, reply in evidence:
        z = old[state]
        p = dec.get((z, j, reply), dec[z])
        train.append((state, j, reply, allowed[state, p]))
    total, valid, best, winners = 0, 0, -1, []
    assignments = partitions(len(STATES), k)
    if k == 2:
        # Include the constant code, exactly like protect.search.
        assignments = chain([(0,)*len(STATES)], assignments)
    for assignment in assignments:
        total += 1
        code = dict(zip(STATES, assignment))
        groups = defaultdict(list)
        for state, j, reply, options in train:
            groups[code[state], j, reply].append((state, options))
        decoder, score = {}, 0
        for key, group in groups.items():
            choices = set.intersection(*(s for _, s in group))
            if not choices:
                break
            gain, neg = max((sum(rewards[state][a] for state, _ in group), -a) for a in choices)
            score += gain
            decoder[key] = -neg
        else:
            valid += 1
            if score > best:
                best, winners = score, []
            if score == best:
                winners.append((code, decoder))
    results = []
    for code, dec in winners:
        _, _, fallback, trans = fit(rewards, moves(), fixed=code)
        decoder = {**fallback, **dec}
        # Count pairs (stored code, accessible order) where replacing the
        # response can change a decision, including an incompatible response.
        sensitive = sum(len({decoder.get((z, j, symbol), decoder[z])
                             for symbol in ("p", "d", "w")}) > 1
                        for z, j in product(sorted(set(code.values())), (0, 1)))
        results.append(((best, code, decoder, trans),
                        dict(partitions=total, feasible=valid, maximizing=len(winners),
                             train_correct=best, reply_sensitive=sensitive,
                             labels_in_pdw_product_order=list(code.values()))))
    return results


def capture(pair, outcomes, reads, policy, s, j, channel):
    # Capture the actual selection in the original evaluator. No action is
    # recomputed from the target or from a guess about the tie-breaking order.
    selected = []

    class Log:
        def __getitem__(self, k):
            selected.append(k)
            return outcomes[s][k]

    metrics = assess(pair, {s: Log()}, reads, policy, s, None, j, channel)
    k, = selected
    return ACTIONS[k], metrics


def run(external=None):
    root = Path(os.environ["AGENTMEM_TAU_RETAIL"])
    sim = Sandbox(root)
    pair = requests(root, *FIXTURES[0])
    train, reads = bank(sim, pair)
    rewards = {s: [int(x["clean"] and not x["duplicate_attempts"]) for x in row]
               for s, row in train.items()}
    old = fit(rewards, moves(), fixed={s: ACTIONS[r.index(1)][0] for s, r in rewards.items()})
    policies, audit, evidence = {"direct": old}, {}, []
    for s, j in product(STATES, range(2)):
        reply = classify(pair[j], json.loads(reads[s][j]))
        evidence.extend([(s, j, s[j]), (s, j, {"open": "p", "accepted": "d"}[reply])])
    for name, risks in (("protected", None), ("no_more_harm", train)):
        p, count = search(rewards, evidence, old, risks=risks)
        policies[name] = p
        audit[name] = dict(partitions=256, feasible=count, train_correct=p[0],
                           labels_in_pdw_product_order=list(p[1].values()))
    for k in (2, 3, 4):
        for pos, (p, stat) in enumerate(choose(rewards, evidence, old, k)):
            key = f"per_order_{k}" + (f"_tie_{pos+1}" if pos else "")
            policies[key] = p
            audit[key] = stat
    by_mode = {}
    for split, task in FIXTURES[1:]:
        pair = requests(root, split, task)
        outcomes, current = bank(sim, pair)
        for mode in ("history", "order", "stale"):
            group = by_mode.setdefault(mode, {})
            for s, j in product(STATES, range(2)):
                base, reference = capture(pair, outcomes, current, old, s, j, mode)
                old_harm = harms(s, base)
                for name, program in policies.items():
                    action, row = capture(pair, outcomes, current, program, s, j, mode)
                    fault = harms(s, action)
                    dup, omit, revoked = (sum(fault[a::3]) for a in range(3))
                    if (row["duplicate_attempts"] != dup or row["omitted"] != bool(omit)
                            or row["wrong_withdrawal"] != bool(revoked)
                            or row["solved"] != (not any(fault))):
                        raise AssertionError("mismatch with executable terminal outcome")
                    if external is not None:
                        check = external(sim, pair, s, action)
                        if (check["solved"], check["duplicate_attempts"], check["omitted_orders"],
                            check["revoked_orders"]) != (row["solved"], dup, omit, revoked):
                            raise AssertionError("external replay discrepancy")
                    t = group.setdefault(name, Counter())
                    t.update(cases=1, solved=row["solved"], correct_orders=2-sum(fault),
                             duplicate=dup, omitted_orders=omit, revoked_orders=revoked,
                             omitted_cases=int(bool(omit)), revoked_cases=int(bool(revoked)),
                             changed=int(action != base), new_errors=int(not subset(old_harm, fault)),
                             regressions=int(reference["solved"] and not row["solved"]),
                             failures_both=int(not reference["solved"] and not row["solved"]),
                             worse_on_both=int(not row["solved"] and not reference["solved"]
                                               and sum(fault) > sum(old_harm)))
                    t["peak_bytes"] = max(t["peak_bytes"], row["payload"])
    totals = {name: {key: sum(mode[name][key] for mode in by_mode.values())
                     for key in by_mode["history"][name]} for name in policies}
    for name, t in totals.items():
        t["peak_bytes"] = max(group[name]["peak_bytes"] for group in by_mode.values())
    return dict(training=audit, channels=by_mode, total=totals)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
