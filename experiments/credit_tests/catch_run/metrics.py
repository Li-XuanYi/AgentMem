"""Independent scoring for the public CATCH Compose contract and paired inference."""

from collections import Counter, defaultdict
import json
import random

SEED = 20260723
N_BOOT = 10000


def decode(value):
    return json.loads(value) if isinstance(value, str) else value


def assess(probe, reference, prediction):
    schema = decode(probe.get("state_schema") or decode(probe["output_contract"])["state_schema"])
    legend = decode(probe["state_legend"])
    actions = probe["action_choices"]
    truth = decode(reference.get("expected_state", reference.get("assignment")))
    target = reference["expected_action"]

    def matches(obj, allow_null=False):
        return (isinstance(obj, dict) and obj.keys() == schema.keys()
                and all((allow_null and v is None) or v in schema[k] for k, v in obj.items()))

    if (not schema or set(schema) != set(legend) or target not in actions or not matches(truth)
            or len(set(actions)) != len(actions) or not probe["question"].strip()
            or any(not domain or len(set(domain)) != len(domain)
                   or set(domain) != set(legend[k])
                   or any(not legend[k][x].strip() for x in domain)
                   for k, domain in schema.items())):
        raise ValueError("probe / reference mismatch")
    status = "missing" if prediction is None else prediction.get("status", "ok")
    if not isinstance(status, str) or not status:
        raise ValueError("invalid prediction status")
    out = {}
    if status == "ok":
        try:
            response = decode(prediction.get("output"))
            if (isinstance(response, dict)
                    and set(response) == {"action", "state", "decision", "rationale"}
                    and isinstance(response["rationale"], str) and response["rationale"].strip()
                    and matches(response["state"], True)
                    and ((response["decision"] == "act" and response["action"] in actions
                          and None not in response["state"].values())
                         or (response["decision"] == "abstain" and response["action"] is None))):
                out = response
        except (ValueError, TypeError):
            pass
        if not out:
            status = "invalid"
    state = out.get("state") == truth
    action = out.get("action") == target and out.get("decision") == "act"
    return dict(status=status, valid=status == "ok", state=state, action=action,
                abstain=out.get("decision") == "abstain", mapping_error=state and not action,
                success=state and action)


def pair_groups(gold):
    groups = defaultdict(list)
    for key, ref in gold.items():
        groups[ref["pair_id"]].append(key)
    for keys in groups.values():
        if (len(keys) != 2 or {gold[k]["variant_id"] for k in keys} != {"variant_1", "variant_2"}
                or any(gold[keys[0]][name] != gold[keys[1]][name] for name in
                       ("cluster_id", "family", "horizon_tokens", "evidence_set_arity"))):
            raise ValueError("incomplete or inconsistent pair")
    return dict(sorted(groups.items()))


def exact_p(effects):
    """Two-sided cluster-level sign test on the sum of within-cluster differences."""
    totals = Counter({0: 1})
    for effect in effects:
        next_totals = Counter()
        for value, mass in totals.items():
            next_totals[value - effect] += mass
            next_totals[value + effect] += mass
        totals = next_totals
    threshold = abs(sum(effects))
    return sum(m for x, m in totals.items() if abs(x) >= threshold) / sum(totals.values())


def holm(pvalues):
    out = {}
    previous = 0
    for rank, key in enumerate(sorted(pvalues, key=pvalues.get)):
        previous = min(1, max(previous, (len(pvalues) - rank) * pvalues[key]))
        out[key] = previous
    return out


class Inference:
    def __init__(self, cluster_ids):
        import numpy as np

        self.groups = defaultdict(list)
        for i, group in enumerate(cluster_ids):
            self.groups[group].append(i)
        self.groups = [self.groups[k] for k in sorted(self.groups)]
        rng = random.Random(SEED)
        choices = range(len(self.groups))
        self.sample = np.asarray([[rng.choice(choices) for _ in choices] for _ in range(N_BOOT)])
        self.den = np.asarray([len(g) for g in self.groups])[self.sample].sum(axis=1)

    def effect(self, values):
        import numpy as np

        totals = [sum(values[i] for i in g) for g in self.groups]
        boot = np.sort(np.asarray(totals)[self.sample].sum(axis=1) / self.den)
        return dict(point=sum(values) / len(values),
                    lo=float(boot[round(.025 * (N_BOOT - 1))]),
                    hi=float(boot[round(.975 * (N_BOOT - 1))]),
                    p=exact_p(totals), nonzero_clusters=sum(x != 0 for x in totals))
