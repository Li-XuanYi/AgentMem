"""Dependency-free integration example. The only read key is in the payload."""

import json

if __package__:
    from .adapter import packet, resume, write
    from .compiler import compile_program, toy_rows
else:
    from adapter import packet, resume, write
    from compiler import compile_program, toy_rows


def sample():
    request = {"order_id": "A", "item_ids": ["a1"], "new_item_ids": ["a2"],
               "payment_method_id": "card"}
    other = {"order_id": "B", "item_ids": ["b1"], "new_item_ids": ["b2"],
             "payment_method_id": "card"}
    # Both requests were authorized. The first was sent, but its reply was lost.
    return {"kind": "dispatched", "request": request, "other": other, "call_id": "x"}


def demo():
    event = sample()
    program = compile_program(toy_rows("PDRU", 1), (0,), cap=3, prefer_reads=True)
    candidates = [0, 1, 2]
    cap = 512
    table = len(program.payload())
    stored = write(event, candidates, cap - table, "compiled", program)
    reads = []

    def lookup(ref):
        # Mock only. Return a current snapshot or None for unknown.
        result = {"order_id": ref, "status": "exchange requested", "exchange_items": ["a1"],
                  "exchange_new_items": ["a2"], "exchange_payment_method_id": "card"}
        reads.append({"ref": ref, "sent": len(packet(ref)), "received": len(packet(result))})
        return result

    plan, unresolved = resume(stored, "compiled", program, lookup)
    return {"event": event, "candidates": candidates, "byte_cap": cap,
            "candidate": json.loads(stored)[2], "payload_bytes": len(stored),
            "program_bytes": table, "lookups": reads, "unresolved": unresolved,
            "proposed_orders": [r["order_id"] for r in plan]}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
