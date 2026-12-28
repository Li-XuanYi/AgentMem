#!/usr/bin/env python3
"""2026-12-27: trace rejected MERIT refund probes to earlier successful writes.
Usage: python -m experiments.receipts.merit_pairs MERIT_ROOT
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def read(path, digest):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"expected MERIT 6ba6705: {path}")
    return [json.loads(line) for line in data.splitlines()]


def check(root):
    folder = root / "runs/phasec/mini3-d1-hard"
    results = read(folder / "results.jsonl",
                   "018ffa0ac9436393b0765c00a8a70a625534542644db3d3c494cd2cf985f103b")
    logs = read(folder / "traces/episodes.jsonl",
                "2ec547b2cbcc7cc3b2b18fc2b0e855fb8255cf9274b8fd6c22b1698cf1cfa0a6")
    traces = {t["episode_id"]: t for t in logs}
    earlier, pairs = {}, []
    probes = 0
    for r in sorted(results, key=lambda x: (x["seed"], x["arc_id"], x["episode_index"])):
        if r["condition"] != "C4" or r["seed"] not in (1, 2):
            continue
        probes += r["dependent"]
        trace = traces[r["episode_id"]]
        memory, *turns = trace["transcript"].split("\n[user] ")
        calls = iter(trace["tool_calls"])
        for turn_index, turn in enumerate(turns):
            user = turn.splitlines()[0]
            for tool in re.findall(r"(?m)^\[tool ([^\]]+)\]", turn):
                call = next(calls)
                if call["name"] != tool:
                    raise ValueError("tool alignment")
                if tool != "refund":
                    continue
                oid = call["args"]["order_id"]
                key = r["seed"], r["arc_id"], oid
                receipt = json.loads(call["out"])
                if receipt.get("ok"):
                    earlier[key] = (r, user, receipt)
                elif (turn_index == 0 and r["dependent"]
                      and receipt.get("error") == "order already refunded"):
                    prev, instruction, paid = earlier[key]
                    amount = paid["refunded_cents"]
                    if not (prev["episode_index"] < r["episode_index"] and paid["order_id"] == oid
                            and oid in user and oid in instruction and f"{amount} cents" in instruction
                            and "NOT process" in instruction and r["pre_satisfied"]):
                        raise ValueError("unverified prior write")
                    fields = [line.split("  (ep")[0] for line in memory.splitlines()
                              if line.startswith(oid + ".")]
                    pairs.append(dict(earlier=prev["episode_id"], later=r["episode_id"],
                                      earlier_passed=prev["success"],
                                      parameters_correct=call["args"]["amount_cents"] == amount,
                                      pending_shown=any("pending_" in line for line in fields),
                                      processed_shown=any("= processed" in line for line in fields)))
        if next(calls, None) is not None:
            raise ValueError("unmatched calls")
    return dict(probes=probes, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
