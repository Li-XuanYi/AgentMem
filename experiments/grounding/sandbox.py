"""Rescore public retail proposals in a local, copy-on-write benchmark fixture."""

import ast
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from typing import Any, Dict, List


DIGESTS = {
    "cancel_pending_order": "c33151a896b62ac87ed1bcbcbd62dabcd47c8c1eaf47bbb5e2f15f8b6283b19d",
    "exchange_delivered_order_items": "d547d44b28e97513d4a15714d4bd2bbca13f76827bfe06b71e1b51a742f44489",
    "modify_pending_order_address": "8f23d24511078ca10818fac8501db358ad699584952233d696a695e78993d001",
    "modify_pending_order_items": "f1a39d42e42c162dc961afa7f1b4d29c73c5a3710a3b9dff318a076213b6c858",
    "modify_pending_order_payment": "6c2d4c329fae0d66d50bd48cb6ae9520167137f8b20d3385fa407aa5b03d2fe5",
    "modify_user_address": "b1f8ac2141056ccee668824d6ab124ce659ea3574e7b186b39af3f558c07ac61",
    "return_delivered_order_items": "7d92e8962c17e5fa9c8e3240d21e31fc1adf5e68100c92bb0f67e0a67ea5b7bf"
}
MODELS = ("gpt-4o", "sonnet-35-new")


def load(path, digest):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != digest:
        raise ValueError(f"unsupported release {path.name}")
    invoke, = [v for v in ast.walk(ast.parse(source)) if isinstance(v, ast.FunctionDef)
               and v.name == "invoke"]
    invoke.decorator_list = []
    scope = dict(json=json, Any=Any, Dict=Dict, List=List)
    exec(compile(ast.Module([invoke], type_ignores=[]), str(path), "exec"), scope)
    return scope["invoke"]


def read(root):
    for model in MODELS:
        rows = json.loads((root/(model+"-retail.json")).read_bytes())
        for x in rows:
            yield model, x


def calls(trace):
    """Time order from assistant calls, no current tool response in the input."""
    for pos, z in enumerate(trace):
        for item in z.get("tool_calls") or ():
            f = item["function"]
            args = f["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            yield pos, f["name"], args


class Sandbox:
    def __init__(self, data, tools):
        self.table = {k: load(tools/(k+".py"), v) for k, v in DIGESTS.items()}
        self.initial = {k: json.loads((data/(k+".json")).read_bytes())
                        for k in ("products", "users", "orders")}
        self.count = Counter()

    def execute(self, actions):
        """Only orders/users mutate. Compare changed rows, including all values."""
        self.count["worlds"] += 1
        db = {k: v.copy() if k != "products" else v for k, v in self.initial.items()}
        touched = {"orders": set(), "users": set()}

        def own(table, key):
            if key in db[table] and key not in touched[table]:
                db[table][key] = deepcopy(db[table][key])
                touched[table].add(key)

        for name, args in actions:
            if name not in self.table:
                continue
            self.count["invokes"] += 1
            oid = args.get("order_id")
            own("orders", oid)
            own("users", args.get("user_id"))
            own("users", db["orders"].get(oid, {}).get("user_id"))
            try:
                self.table[name](data=db, **deepcopy(args))
            except (KeyError, TypeError, ValueError, IndexError):
                self.count["exceptions"] += 1  # upstream returns an error and continues
        def encode(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":"))

        return {(table, k): encode(db[table][k]) for table in touched for k in touched[table]
                if encode(db[table][k]) != encode(self.initial[table][k])}


class Score:
    """Evaluator boundary. Hold all other proposals and response text fixed."""

    def __init__(self, world, row):
        self.world = world
        info = row["info"]
        task = info["task"]
        self.target = world.execute((a["name"], a["kwargs"]) for a in task["actions"])
        self.scored = bool(info.get("reward_info"))
        self.text = bool(task["outputs"])
        self.fixed = self.scored
        if task["outputs"]:
            # Keep the released answer check unchanged in every intervention.
            self.fixed &= bool((info.get("reward_info") or {}).get("info", {}).get("r_outputs"))
        self.plan = [(k, a) for _, k, a in calls(row["traj"])]
        self.published = int(row["reward"])
        self.strict = self.grade(self.plan)

    def legacy(self, plan):
        if not self.scored:
            return 0
        return int(self.fixed) if self.text else self.grade(plan)

    def grade(self, plan):
        same = self.world.execute(plan) == self.target
        return int(same and self.fixed)
