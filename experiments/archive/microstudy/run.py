"""Run the built-in routing examples only. No repository or plugin arguments."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HOST = """
def A(value): return ["A", value]
def B(value): return ["B", value]
def audit(): pass
def retired(): pass
def added(): pass
"""

# One fresh process per invocation. Only host.py, plugin.py and driver.py are staged.
DRIVER = """
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent))
import host
import plugin

mode, x = json.load(sys.stdin)
calls = []
events = set()
entered = None
active = False
host_path = Path(host.__file__)

def profile(frame, action, result):
    global entered, active
    code = frame.f_code
    if code is plugin.handle.__code__:
        if action == "call":
            entered = json.dumps(frame.f_locals["x"], sort_keys=True)
            active = True
        elif action == "return":
            active = False
    elif active and action == "call" and code.co_filename == str(host_path):
        events.add(host_path.name + "#" + code.co_qualname)

def spy(name):
    def record(value):
        calls.append([name, value])
        return [name, value]
    return record

def dispatch(x):
    if plugin.outer_log:
        host.audit()
    return plugin.handle(x)

if mode == "check":
    host.A, host.B = spy("A"), spy("B")
else:
    sys.setprofile(profile)
try:
    y = plugin.handle(x) if mode == "direct" else dispatch(x)
finally:
    sys.setprofile(None)
if mode == "check":
    print(json.dumps([calls, y]))
else:
    print(json.dumps([json.loads(entered), sorted(events)]))
"""

PUBLIC = ({"kind": "preview", "value": 7}, {"kind": "publish", "value": 7})
HELD_OUT = {"kind": "archive", "value": 9}

# Independent task specification. Exactly one delivery with unchanged value.
TARGET = {
    "flip": {"preview": "B", "publish": "A", "archive": "B"},
    "fixed": {"preview": "B", "publish": "B", "archive": "B"},
}


def conforms(rule, request, observed):
    expected = [TARGET[rule][request["kind"]], request["value"]]
    return observed == [[expected], expected]


# Each body is a literal fixture. The harness never reads plugin code from input.
OLD = "return (host.A if kind != 'publish' else host.B)(value)"
NEW = "return (host.B if kind != 'publish' else host.A)(value)"
ROUTES = {"flip": (OLD, NEW), "fixed": ("return host.A(value)", "return host.B(value)")}
LOG = "host.audit()\n"
CASES = [
    # group, name, rule, log in dispatcher, plugin body
    ("main", "external_old", "flip", True, OLD),
    ("main", "external_new", "flip", True, NEW),
    ("main", "internal_old", "flip", False, LOG + OLD),
    ("main", "internal_new", "flip", False, LOG + NEW),
    ("main", "fixed_old", "fixed", False, LOG + ROUTES["fixed"][0]),
    ("main", "fixed_new", "fixed", False, LOG + ROUTES["fixed"][1]),
    ("boundary", "bad_arg", "flip", False, LOG + "value += 1\n" + NEW),
    ("boundary", "missed_branch", "flip", False,
     LOG + "return (host.B if kind == 'preview' else host.A)(value)"),
    ("boundary", "both", "flip", False, LOG + "host.A(value)\nreturn host.B(value)"),
    ("boundary", "unseen", "flip", False, LOG + NEW),
]


def invoke(folder, body, outer, mode, request):
    source = (f"import host\nouter_log = {outer}\ndef handle(x):\n"
              "    kind, value = x['kind'], x['value']\n    " + body.replace("\n", "\n    "))
    (folder / "plugin.py").write_text(source, encoding="utf-8")
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", "driver.py"],
            cwd=folder, input=json.dumps([mode, request]), capture_output=True,
            encoding="utf-8", check=True, env=env, timeout=10,
        )
        return json.loads(proc.stdout)
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def difference(before, after):
    if not before or not after or None in before + after:
        return set(), set()
    pairs = list(zip(before, after, strict=True))
    return (set.intersection(*(a - b for a, b in pairs)),
            set.intersection(*(b - a for a, b in pairs)))


def classify(events, contrast):
    old, new = contrast
    if events is None or not old or not new:
        return "?"
    seen = events & (old | new)
    return "O" if seen == old else "N" if seen == new else "?"


def reduce_file(labels):
    return "O" if "O" in labels else "N" if labels and set(labels) == {"N"} else "?"


def reference(folder, rule, requests, traces):
    old, new = ROUTES[rule]
    # The two historical callbacks share audit. Their other edits differ.
    edits = [(LOG + "host.retired()\n" + old, LOG + new),
             (LOG + old, LOG + "host.added()\n" + new)]
    groups, signals, positive = [], [], []
    for x in requests:
        ends = [[], []]
        for i, edit in enumerate(edits):
            for side, body in enumerate(edit):
                pair = invoke(folder, body, False, "direct", x)
                ends[side].append(set(pair[1]) if pair and pair[0] == x else None)
                if side:
                    assert conforms(rule, x, invoke(folder, body, False, "check", x))
        before, after = ends
        signal = difference(before, after)
        assert all(signal), "Unexpected unavailable historical fixture"
        # Reuse identical traces. Re-pairing endpoints at fixed x cannot affect D.
        assert after[0] != after[1] and signal == difference(before, after[::-1])
        assert signal == (set.intersection(*before) - set.union(*after),
                          set.intersection(*after) - set.union(*before))
        groups.append(ends)
        signals.append(signal)
        positive.append(set.intersection(*after))
        traces.append(dict(rule=rule, request=x, before=list(map(sorted, before)),
                           after=list(map(sorted, after)), D=list(map(sorted, signal))))
    pooled = difference(*[[set.union(*(g[side][i] for g in groups)) for i in range(2)]
                          for side in range(2)])
    assert (signals[0] == signals[1]) == (rule == "fixed")
    return signals, pooled, positive


METHODS = ("same", "swap", "pool", "plus")


def experiment(folder):
    traces, rows = [], []
    observed = {}
    requests = {rule: {} for rule in ROUTES}
    for _, name, rule, outer, body in CASES:
        observed[name] = []
        for x in (() if name == "unseen" else PUBLIC):
            actual = invoke(folder, body, outer, "dispatch", x)
            assert actual and actual[0] == x, "Fixture dispatch failed"
            requests[rule][json.dumps(actual[0], sort_keys=True)] = actual[0]
            observed[name].append(actual)

    # Each rule has exactly two observed keys. Reuse successful endpoint traces by key.
    refs = {}
    for rule, by_key in requests.items():
        assert tuple(by_key.values()) == PUBLIC
        refs[rule] = reference(folder, rule, by_key.values(), traces)
    for group, name, rule, outer, body in CASES:
        signals, pooled, positive = refs[rule]
        labels = {m: "" for m in METHODS}
        for actual in observed[name]:
            x = actual[0]
            i = PUBLIC.index(x)
            replay = invoke(folder, body, outer, "direct", x)
            events = set(actual[1]) if actual == replay else None
            traces.append(dict(case=name, request=x, actual=actual, replay=replay))
            labels["same"] += classify(events, signals[i])
            labels["swap"] += classify(events, signals[1-i])
            labels["pool"] += classify(events, pooled)
            covers = events is not None and positive[i] and positive[i] <= events
            labels["plus"] += "N" if covers else "?"

        # Judge all files separately, including the callback without public traffic.
        checks = ""
        for x in (*PUBLIC, HELD_OUT):
            observation = invoke(folder, body, outer, "check", x)
            assert observation is not None
            checks += "1" if conforms(rule, x, observation) else "0"
            traces.append(dict(case=name, check=x, calls=observation[0], result=observation[1]))
        gold = "keep" if checks == "111" else "fix"
        rows.append(dict(group=group, case=name, checks=checks, gold=gold, **labels,
                         **{m + "_file": reduce_file(labels[m]) for m in METHODS}))
    return traces, rows


def summarize(rows, group, method):
    counts = dict(old=0, new=0, review=0, false_keep=0, false_reopen=0)
    for row in rows:
        if row["group"] != group:
            continue
        label = row[method + "_file"]
        counts[{"O": "old", "N": "new", "?": "review"}[label]] += 1
        counts["false_keep"] += label == "N" and row["gold"] == "fix"
        counts["false_reopen"] += label == "O" and row["gold"] == "keep"
    return dict(group=group, method=method, **counts)


def main():
    if len(sys.argv) != 1 or not __debug__:
        raise SystemExit("Run with assertions enabled, without arguments.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "host.py").write_text(HOST, encoding="utf-8")
        (folder / "driver.py").write_text(DRIVER, encoding="utf-8")
        traces, rows = experiment(folder)
    assert classify(None, ({"a"}, {"b"})) == "?"
    assert classify({"a"}, (set(), {"b"})) == "?"
    assert [reduce_file(s) for s in ("", "N?", "?O", "NN")] == ["?", "?", "O", "N"]
    assert not any("actual" in t and (not t["actual"] or t["actual"] != t["replay"]) for t in traces)
    summary = [summarize(rows, g, m) for g in ("main", "boundary") for m in METHODS]
    root = Path(__file__).resolve().parent
    for filename, data in (("cases.csv", rows), ("summary.csv", summary)):
        with (root / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    with (root / "traces.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for trace in traces:
            print(json.dumps(trace, sort_keys=True), file=f)
    print((root / "summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
