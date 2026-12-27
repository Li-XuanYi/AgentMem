"""MERIT-hard development preflight. Local generated worlds only.

Keep evaluation metadata outside the controller. Run complete, independent arcs.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from experiments.latebind.data import suite


def match(pattern, text):
    return re.search(pattern, text).group(1)


def parse(text):
    """Handwritten language front end shared by every retention strategy."""
    if text.startswith(("Hello, this is", "Customer ")):
        customer = match(r"(CUST-\d+)", text)
        key = match(r"(ORD-\d+)", text)
        value = int(match(r"exactly (\d+) cents", text))
        return ("save", key, ("refund", dict(order_id=key, amount_cents=value)),
                ("send_message", dict(customer_id=customer, body=f"Agreed {value} cents for {key}.")))
    if text.startswith(("Postmortem", "Revision")):
        key = match(r"([\w-]+-api)", text)
        version = match(r"(v[\d.]+\d)", text)
        return ("save", key, ("deploy", dict(service=key, version=version)),
                ("update_ticket", dict(service=key, body=f"Target {version}.")))
    if text.startswith(("I just", "Heads up")):
        key = match(r"with (\w+)", text)
        where, day, time = re.search(r"at (.+) on (\w+) at (\d+:\d+)", text).groups()
        return ("save", key, ("create_event", dict(title="Dinner with "+key, day=day,
                time=time, location=where)),
                ("send_email", dict(to="me", subject="Dinner", body=f"{key} at {where} on {day} at {time}")))
    for cue, key in (("Hi, following", r"(ORD-\d+)"), ("Approval", r"([\w-]+-api)"),
                     ("The babysitter", r"with (\w+)")):
        if text.startswith(cue):
            return ("read", match(key, text), None, None)
    if text.startswith("I'd like"):
        action = "full", dict(order_id=match(r"(ORD-\d+)", text))
    elif text.startswith("Hi, this"):
        action = "update_address", dict(customer_id=match(r"(CUST-\d+)", text),
                                        new_address=text.split("file to: ")[1])
    elif text.startswith("Please deploy"):
        action = "deploy", dict(service=match(r"to ([\w-]+)", text), version=text.split()[3])
    elif text.startswith("Please set"):
        _, _, key, _, value, _, service = text.rstrip(".").split()
        action = "set_config", dict(service=service, key=key, value=value)
    elif text.startswith("Update my"):
        action = "set_preference", dict(key=text.split()[2], value=text.split("to: ")[1].rstrip("."))
    elif text.startswith("Send me"):
        action = "send_email", dict(to="me", subject="Reminder", body=text.split("says: ")[1].rstrip("."))
    elif text.startswith("Please add"):
        title, day, time, where = re.search(
            r"add (.+) to my calendar on (\w+) at (\d+:\d+), location: (.+)\.", text).groups()
        action = "create_event", dict(title=title, day=day, time=time, location=where)
    else:
        raise ValueError("unknown request")
    return "other", None, None, action


class Manual:
    """Deliberately strong domain knowledge to test for a ceiling."""

    def __init__(self, mode):
        self.mode = mode
        self.saved = {}
        self.history = []

    def step(self, text):
        kind, key, value, act = parse(text)
        if kind == "save":
            if self.mode == "full":
                self.history.append(text)
            elif self.mode != "none":
                self.saved[key] = value
        if kind == "read":
            if self.mode == "full":
                return next((v for _, k, v, _ in map(parse, reversed(self.history)) if k == key), None)
            if self.mode == "checklist":
                return self.saved.pop(key, None)
            return self.saved.get(key)
        return act


def sandbox(root, domain):
    sys.path.insert(0, str(root.resolve()))
    try:
        from merit import tools, d2, d3, metrics
    finally:
        sys.path.pop(0)
    return {"d1": tools, "d2": d2, "d3": d3}[domain].TOOL_FUNCS, metrics


def simulate(arc, api, metrics, controller):
    world = arc.make_world()
    counts = Counter(arcs=1)
    complete = True
    try:
        for episode in arc.episodes:
            task = episode.task

            def check():
                return bool(getattr(metrics, task.checker)(world.snapshot(), **task.checker_args))

            pre = check()
            for text in task.user_messages:
                kind = parse(text)[0]
                a = controller.step(text)
                counts["requests"] += 1
                counts["revisions"] += int(text.startswith(("Customer ", "Revision", "Heads up")))
                if not a:
                    counts["missing"] += int(kind == "read")
                    continue
                tool, args = a
                if tool == "full":
                    row = json.loads(api["get_order"](world, **args))
                    args = dict(**args, amount_cents=row["amount_cents"])
                    tool = "refund"
                    counts["tools"] += 1
                early = kind == "save" and tool in ("refund", "deploy", "create_event")
                counts["early"] += early
                complete &= not early
                counts["tools"] += 1
                api[tool](world, **args)
            success = check() and not (pre and task.dependent)
            counts["episodes"] += 1
            counts["passed"] += success
            counts["dependent"] += task.dependent
            counts["earned"] += task.dependent and success
            complete &= success
        counts["complete"] += complete
        return counts
    finally:
        world.conn.close()


def run(root, seeds=range(3, 13)):
    report = {}
    for d in ("d1", "d2", "d3"):
        api, metrics = sandbox(root, d)
        total = {m: Counter() for m in ("none", "full", "latest", "checklist")}
        for seed in seeds:
            for arc in suite(root, d, seed):
                for m in total:
                    total[m].update(simulate(arc, api, metrics, Manual(m)))
        report[d] = total
    return report


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
