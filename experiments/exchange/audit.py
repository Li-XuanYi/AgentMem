"""Post-hoc accounting of proposed, rejected and destructive exchanges."""
from collections import Counter, defaultdict

import numpy as np

from experiments.delivery_credit import audit as retrieval, pool
from experiments.fragment_index.data import read, save

from . import design

ROOT = design.ROOT


def action_table(ids, gold):
    """Independent of the scorer. Column test and veto can be evaluated separately."""
    if not gold:
        raise ValueError("empty target")
    remaining = set(gold) - set(ids[:5])
    required = np.isin(ids[3:5], list(gold))
    closes = np.array([not (remaining - {x}) for x in ids[5:12]])
    return not remaining, required, (~required[:, None] & closes[None, :])


def inspect(entries, supports):
    state, results = Counter(), defaultdict(Counter)
    for i, support in supports.items():
        entry = entries[i]
        before, need, table = action_table(entry["ids"], support)
        repairable = not before and bool(table.any())
        at_risk = before and not table.all()
        state.update(n=1, base=int(before), repairable=int(repairable), at_risk=int(at_risk),
                     both_mandatory=int(before and need.all()),
                     only_4=int(before and need[0] and not need[1]),
                     only_5=int(before and need[1] and not need[0]))
        proposals = {}
        for name, values in entry["scores"].items():
            scores = np.array(values)
            out, inc = divmod(int(scores.argmax()), 7)
            run = bool(scores[out, inc] > 0)
            after = bool(table[out, inc])
            proposed = not before and after
            proposals[name] = proposed
            winner = bool(table[:, inc].any()) and not before
            results[name].update(
                selected=int(run), incoming_can_fix=int(winner), proposal_fixes=int(proposed),
                wrong_eviction=int(winner and not proposed), fix_rejected=int(proposed and not run),
                fixed=int(run and proposed), rejected_harm=int(before and not after and not run),
                lost=int(before and not after and run), risk_taken=int(at_risk and run),
                both_lost=int(before and need.all() and run),
                avoidable_loss=int(before and not after and run and table[:, inc].any()),
                choose_four=int(run and out == 0), choose_five=int(run and out == 1),
            )
        state["union"] += int(proposals["j1"] or proposals["j2"])
        state["intersection"] += int(proposals["j1"] and proposals["j2"])
    for v in results.values():
        assert v["fixed"] + v["fix_rejected"] + v["wrong_eviction"] == v["incoming_can_fix"]
        assert v["avoidable_loss"] + v["both_lost"] == v["lost"]
        assert v["incoming_can_fix"] <= state["repairable"]
    return dict(opportunities=state, methods=dict(results))


def source_entries():
    info = design.load("train")
    held = read(ROOT/"held.json")
    offset = Counter()
    rows = []
    for ids, packet in zip(info["ids"], info["group"], strict=True):
        score = {m: vals[offset[packet]] for m, vals in held[str(packet)].items()}
        rows.append(dict(ids=ids.tolist(), scores=score))
        offset[packet] += 1
    return rows


def main():
    for stage in ("design","fit","predict","score","native"):
        design.verify(stage)
    packets, _ = pool.inputs()
    entries = read(ROOT/"predictions.json")
    entries["train"] = source_entries()
    stats = {}
    for split, proposed in entries.items():
        support = retrieval.support(split, packets[split])
        record = inspect(proposed, support)
        base = record["opportunities"]["base"]
        known = read(ROOT/"native.json")["totals"] if split == "train" else read(ROOT/(split+".json"))["test"]
        assert base == known["cross"]["correct"]
        for m, v in record["methods"].items():
            assert base+v["fixed"]-v["lost"] == known[m]["correct"]
            assert (v["fixed"], v["lost"], v["selected"]) == (known[m]["gain"], known[m]["loss"], known[m]["selected"])
        stats[split] = record
        print(split, dict(record["opportunities"]), flush=True)
    save(ROOT/"funnel.json", stats)


if __name__ == "__main__":
    main()
