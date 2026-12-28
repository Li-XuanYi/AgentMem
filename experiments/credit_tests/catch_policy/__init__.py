"""Pre-probe, checkpoint-bounded writers. See PLAN.md for the frozen comparison."""

from __future__ import annotations

import re
from itertools import combinations
from typing import Callable

__all__ = ["select", "structure"]
_WORDS = re.compile(r"[^\W_]+")
_ROW = re.compile(r"^\s*(.+?)\s*->\s*(\S+)\s*$")
_NAMES = ("C1", "coverage", "table_lexical", "head_tail")


def _words(text):
    return set(_WORDS.findall(text.casefold()))


def _table(texts):
    for i, text in texts.items():
        if "->" not in text:
            continue
        rows = []
        for line in text.splitlines():
            match = _ROW.fullmatch(line)
            if match:
                cells = tuple(s.strip().casefold() for s in match[1].split(";"))
                if all(cells):
                    rows.append((cells, match[2]))
        if len(rows) >= 2 and len({len(cells) for cells, _ in rows}) == 1:
            return i, rows
    return None, []


def _edges(rows):
    for (left, a), (right, b) in combinations(rows, 2):
        changes = [(u, v) for u, v in zip(left, right) if u != v]
        if len(changes) == 1:
            yield changes[0], a != b


def structure(events) -> dict:
    """Report unweighted row and unordered one-factor edge counts."""
    _, rows = _table({i: e["content"] for i, e in enumerate(events)})
    edges = list(_edges(rows))
    return dict(rows=len(rows), actions=len({a for _, a in rows}),
                edges=sum(changed for _, changed in edges), possible_edges=len(edges))


def _fraction(query, words):
    return len(query & words) / len(query) if query else 0.0


def _winners(a, b):
    return (a > 0 and a >= b, b > 0 and b >= a)


def _credit(pair, terms, scores):
    """Simulate deleting each unique maximal witness, holding other cells fixed."""
    left, right = map(_words, pair)
    common = left & right
    left, right = left - common, right - common
    best, runner_up, witness = [0., 0.], [0., 0.], [None, None]
    for i, words in terms.items():
        diff = _fraction(left, words) - _fraction(right, words)
        if not diff:
            continue
        side = int(diff < 0)
        value = abs(diff) * (1 + _fraction(common, words))
        scores[i][2] = max(scores[i][2], value)
        if value > best[side]:
            runner_up[side], best[side], witness[side] = best[side], value, i
        else:
            runner_up[side] = max(runner_up[side], value)
    for side, i in enumerate(witness):
        if i is None or best[side] == runner_up[side]:
            continue
        after = best.copy()
        after[side] = runner_up[side]
        scores[i][0] += _winners(*best) != _winners(*after)
        # Opposing support is unchanged, so the signed lead falls by this amount.
        scores[i][1] += best[side] - runner_up[side]


def _rank(name, texts):
    if name != "head_tail":
        table, rows = _table(texts)
        if rows:
            query = _words(" ".join(cell for cells, _ in rows for cell in cells))
            terms = {i: _words(s) for i, s in texts.items() if i != table}
            scores = {i: [0, 0., 0., len(words & query)] for i, words in terms.items()}
            if name != "table_lexical":
                for pair, changed in _edges(rows):
                    if changed or name == "coverage":
                        _credit(pair, terms, scores)
            return [table, *sorted(terms, key=scores.get, reverse=True)]
    ids = list(texts)
    return [ids[k // 2 if k % 2 == 0 else -1 - k // 2] for k in range(len(ids))]


def _pack(order, texts, lengths, separator, budget, count_tokens):
    remaining, kept = budget, []
    for i in order:
        cost = lengths[i] + (separator if kept else 0)
        if cost <= remaining:
            kept.append(i)
            remaining -= cost
    # Subword tokenization can change across boundaries. Check the exact artifact.
    while kept:
        ordered = sorted(kept)
        if count_tokens("\n".join(texts[i] for i in ordered)) <= budget:
            return ordered
        kept.pop()
    return []


def select(events, checkpoint_ids, budget: int,
           count_tokens: Callable[[str], int]) -> dict[str, list[int]]:
    """Use event IDs only for checkpoint boundaries. Return chronological positions."""
    retained = {name: [] for name in _NAMES}
    boundaries = iter(checkpoint_ids)
    sentinel = object()
    target, start = next(boundaries, sentinel), 0
    separator = count_tokens("\n")
    for end, event in enumerate(events, 1):
        if event["event_id"] == target:
            target = next(boundaries, sentinel)
        elif end < len(events):
            continue
        # All derived data is local to a checkpoint. Memoize identical pure calls
        # within this update only. Each policy ranks solely its own visible text.
        lengths, packed = {}, {}
        for name, previous in retained.items():
            visible = previous + list(range(start, end))
            texts = {i: events[i]["content"] for i in visible}
            for i, content in texts.items():
                if i not in lengths:
                    lengths[i] = count_tokens(content)
            order = tuple(_rank(name, texts))
            if order not in packed:
                packed[order] = _pack(order, texts, lengths, separator, budget, count_tokens)
            retained[name] = packed[order].copy()
        start = end
    if target is not sentinel:
        raise ValueError("checkpoint IDs must occur in trajectory order")
    return retained
