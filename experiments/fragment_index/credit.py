"""W3. Learn a write-time cut from delayed training-only top-five feedback."""

import re
from fractions import Fraction
from typing import NamedTuple

import numpy as np


_LEARNED = ("w3", "w3_relevance", "w3_count", "w3_positive", "w3_shuffle")
_HALF = Fraction(1, 2)
_K = 5


def _directions(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, where=norms > 0, out=np.zeros_like(rows))


def features(chunks, x):
    """One row per legal boundary, using only this session at write time."""
    n = len(chunks)
    x = np.asarray(x, dtype=np.float64)
    if not n or x.shape != (n, 384) or not np.isfinite(x).all():
        raise ValueError("expected a nonempty session and finite [n, 384] vectors")
    if n == 1:
        return np.zeros((1, 6))

    k = np.arange(1, n)
    u = _directions(x.cumsum(axis=0)[:-1])
    v = _directions(x[::-1].cumsum(axis=0)[-2::-1])
    coverage = np.maximum(x @ u.T, x @ v.T).min(axis=0)
    gram = x @ x.T
    jump = (1 - gram.diagonal(1)) / 2

    # Exclude self and take the nearest positive cosine on the same side.
    np.fill_diagonal(gram, 0)
    left = np.maximum.accumulate(gram, axis=1)[:, :-1]
    right = np.maximum.accumulate(gram[:, ::-1], axis=1)[:, -2::-1]
    redundancy = np.where(np.arange(n)[:, None] < k, left, right).mean(axis=0)

    terms = [set(re.findall(r"[a-z0-9]+", text.lower())) for text in chunks]
    union = set().union(*terms)
    seen, overlap = set(), []
    last = {term: i for i, chunk in enumerate(terms) for term in chunk}
    for i, chunk in enumerate(terms[:-1]):
        seen.update(chunk)
        overlap.append(sum(last[t] > i for t in seen) / max(1, len(union)))

    return np.column_stack((
        1 - np.abs(2 * k - n) / n,
        (1 - (u * v).sum(axis=1)) / 2,
        (1 + coverage) / 2,
        jump, overlap, redundancy,
    ))


def _relative(num, den, size):
    """size is the number of candidates, including a singleton placeholder."""
    return max(1, min(size, (size + 1) * int(num) // int(den))) - 1


def _choose(w, x):
    scores = x @ w
    best = int(np.argmax(scores))
    half = _relative(1, 2, len(x))
    return half if scores[half] == scores[best] else best


def select(models, feature_matrix):
    """Return zero-based cut indices. Neither query nor history is available."""
    return {
        name: (_relative(*w, len(feature_matrix)) if name == "w3_fixed"
               else _choose(w, feature_matrix))
        for name, w in models.items()
    }


def pack(models):
    """Unpadded deployment coefficients for separate 512-byte headers."""
    payloads = {}
    for name, w in models.items():
        payload = np.asarray(w, dtype="<f8").tobytes()
        if len(payload) > 512:
            raise ValueError(f"{name} exceeds the global parameter budget")
        payloads[name] = payload
    return payloads


class _Feedback(NamedTuple):
    base: np.ndarray      # [queries, sessions]
    hits: np.ndarray      # [queries]
    count: np.ndarray     # [queries, all candidate boundaries]
    credit: np.ndarray


class _Dialogue:
    """Flatten session-specific candidate columns without padding the scores."""

    def __init__(self, dialogue):
        self.x = [np.asarray(x, dtype=np.float64) for x in dialogue["X"]]
        self.y = np.asarray(dialogue["Y"], dtype=bool)
        if not self.x or self.y.ndim != 2 or self.y.shape[1] != len(self.x):
            raise ValueError("Y must have one column per session")
        self.gold = self.y.sum(axis=1)
        if not self.gold.all():
            raise ValueError("training questions must have mapped evidence")
        if len(dialogue["S"]) != len(self.x):
            raise ValueError("expected one score matrix per session")
        for x, scores in zip(self.x, dialogue["S"]):
            if (x.ndim != 2 or not len(x) or not np.isfinite(x).all()
                    or np.shape(scores) != (len(self.y), len(x))):
                raise ValueError("inconsistent training candidates or scores")
        self.s = np.column_stack(dialogue["S"]).astype(np.float64, copy=False)
        if not np.isfinite(self.s).all():
            raise ValueError("nonfinite training scores")
        widths = [len(x) for x in self.x]
        self.start = np.cumsum([0] + widths[:-1])
        self.owner = np.repeat(np.arange(len(widths)), widths)
        self.centered = np.vstack([x - x.mean(axis=0) for x in self.x])

    def cuts(self, w):
        return tuple(_choose(w, x) for x in self.x)

    def relative(self, ratio):
        return tuple(_relative(ratio.numerator, ratio.denominator, len(x)) for x in self.x)

    def rank(self, cuts):
        base = self.s[:, self.start + cuts]
        order = np.argsort(-base, axis=1, kind="stable")
        count = np.take_along_axis(self.y, order[:, :_K], axis=1).sum(axis=1)
        return base, order, count

    def hits(self, cuts):
        return self.rank(cuts)[2] == self.gold

    def feedback(self, cuts):
        base, order, count = self.rank(cuts)
        hits = count == self.gold
        if len(self.x) <= _K:
            zeros = np.zeros(self.s.shape, dtype=np.int8)
            return _Feedback(base, hits, zeros, zeros)

        # A single replacement crosses either the old fifth or sixth session.
        inside = np.zeros_like(self.y)
        np.put_along_axis(inside, order[:, :_K], True, axis=1)
        rival = np.where(inside, order[:, [_K]], order[:, [_K - 1]])
        threshold = np.take_along_axis(base, rival, axis=1)[:, self.owner]
        enters = ((self.s > threshold)
                  | ((self.s == threshold) & (self.owner < rival[:, self.owner])))
        direction = enters.astype(np.int8) - inside[:, self.owner]
        gain = self.y.astype(np.int8) - np.take_along_axis(self.y, rival, axis=1)
        delta = direction * gain[:, self.owner]
        now = count[:, None] + delta == self.gold[:, None]
        return _Feedback(base, hits, delta, now.astype(np.int8) - hits[:, None])

    def double_ceiling(self, base):
        """Exact per-question oracle for up to two independently chosen edits."""
        if len(self.x) <= _K:
            return np.ones(len(self.y), dtype=bool)
        high = np.maximum.reduceat(self.s, self.start, axis=1)
        low = np.minimum.reduceat(self.s, self.start, axis=1)
        evidence = np.where(self.y, base, np.inf)
        # A larger session index loses a tie. Promote the weakest evidence first.
        n = len(self.x)
        weakest = n - 1 - np.argsort(evidence[:, ::-1], axis=1, kind="stable")
        rows = np.arange(len(base))
        possible = np.zeros(len(base), dtype=bool)
        for m in range(3):
            if m:
                col = weakest[:, m - 1]
                evidence[rows, col] = np.where(self.y[rows, col], high[rows, col], np.inf)
            last = n - 1 - evidence[:, ::-1].argmin(axis=1)
            threshold = evidence[rows, last][:, None]
            wins_tie = np.arange(n) < last[:, None]
            ahead = ~self.y & ((base > threshold) | ((base == threshold) & wins_tie))
            stuck = ~self.y & ((low > threshold) | ((low == threshold) & wins_tie))
            # At most 2-m blockers can be demoted, and stuck blockers never can.
            limit = _K - self.gold
            possible |= ((ahead.sum(axis=1) <= limit + 2 - m)
                         & (stuck.sum(axis=1) <= limit))
        return possible

    def target(self, name, feedback, rng):
        if name == "w3_relevance":
            # The old S term is constant across this session and centers out.
            sign = 2 * self.y.astype(np.int8) - 1
            t = (self.s * sign[:, self.owner]).sum(axis=0)
        elif name == "w3_count":
            t = feedback.count.sum(axis=0, dtype=np.float64)
        elif name == "w3_positive":
            t = (feedback.credit > 0).sum(axis=0, dtype=np.float64)
        else:
            t = feedback.credit.sum(axis=0, dtype=np.float64)
        for start, x in zip(self.start, self.x):
            block = t[start:start + len(x)]
            if name == "w3_shuffle":
                rng.shuffle(block)
            block -= block.mean()
        return t

    def diagnose(self, cuts, feedback, new_cuts):
        base, hits, _, credit = feedback
        fixed = (credit > 0).any(axis=1)
        single = hits | fixed
        double = self.double_ceiling(base)
        policy = self.hits(new_cuts)
        report = {
            "questions": len(hits), "sessions": len(cuts),
            "alternatives": len(hits) * (len(self.owner) - len(cuts)),
            "base_hits": int(hits.sum()),
            "single_fixes": int(fixed.sum()),
            "single_losses": int((credit < 0).any(axis=1).sum()),
            "single_ceiling": int(single.sum()),
            "double_ceiling": int(double.sum()),
            "double_only_fixes": int((double & ~single).sum()),
            "changed": sum(a != b for a, b in zip(cuts, new_cuts)),
            "policy_hits": int(policy.sum()),
            "policy_fixes": int((policy & ~hits).sum()),
            "policy_losses": int((hits & ~policy).sum()),
        }
        evidence = self.y[:, self.owner]
        for label, events in (("positive", credit > 0), ("negative", credit < 0)):
            report[label] = int(events.sum())
            report[label + "_evidence"] = int((events & evidence).sum())
            report[label + "_distractor"] = int((events & ~evidence).sum())
        return report


def _fixed_ratio(data):
    ratios = {_HALF}
    for n in {len(x) + 1 for d in data for x in d.x}:
        ratios.update(Fraction(k, n) for k in range(1, n))

    def objective(ratio):
        hits = sum(int(d.hits(d.relative(ratio)).sum()) for d in data)
        return -hits, abs(ratio - _HALF), ratio

    best = min(ratios, key=objective)
    return [float(best.numerator), float(best.denominator)]


def fit(dialogues):
    """Fit two rounds on training dialogues only. Both outputs are JSON-safe."""
    data = [_Dialogue(d) for d in dialogues]
    if not data:
        raise ValueError("expected at least one training dialogue")
    width = data[0].centered.shape[1]
    if not 1 <= width <= 64:
        raise ValueError("one to 64 float64 parameters fit in the header")
    gram = np.eye(width)
    for d in data:
        gram += d.centered.T @ d.centered

    models, diagnostics = {}, {"rounds": []}
    for base in ("half", "w3_once"):
        rng = np.random.Generator(np.random.PCG64(20261228))
        rhs = {name: np.zeros(width) for name in _LEARNED}
        references = []
        for d in data:
            cache = {}
            for name in _LEARNED:
                cuts = d.relative(_HALF) if base == "half" else d.cuts(models[name])
                if cuts not in cache:
                    cache[cuts] = d.feedback(cuts)
                feedback = cache[cuts]
                rhs[name] += d.centered.T @ d.target(name, feedback, rng)
                if name == "w3":
                    references.append((cuts, feedback))
        for name in _LEARNED:
            models[name] = np.linalg.solve(gram, rhs[name]).tolist()
        if base == "half":
            models["w3_once"] = models["w3"].copy()

        reports = [d.diagnose(cuts, feedback, d.cuts(models["w3"]))
                   for d, (cuts, feedback) in zip(data, references)]
        total = {key: sum(r[key] for r in reports) for key in reports[0]}
        for report in reports + [total]:
            report["change_rate"] = report["changed"] / report["sessions"]
        diagnostics["rounds"].append({"base": base, "by_dialogue": reports, "total": total})
    models["w3_fixed"] = _fixed_ratio(data)
    return models, diagnostics
