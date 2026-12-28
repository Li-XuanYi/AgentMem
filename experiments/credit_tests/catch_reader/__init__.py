"""Frozen CATCH executor. Python 3.10+, CPU, stateless, no file access."""

import json
import re


_STOP = set("the a an is was are were will be been being has have had of to it its "
            "that this still now remains remain".split())
_EQUIV = {
    "active": "in force|in effect|live|ongoing",
    "expired": "lapsed|elapsed|timed out|run out|ended",
    "ahead": "in the future|upcoming|yet to come|yet to pass|not yet passed",
    "passed": "in the past|behind us|already past|gone by",
    "deadline": "due date|cutoff|cut off|time limit",
    "obligation": "duty|commitment",
    "valid": "in good standing",
    "invalid": "void|voided",
    "allowed": "permitted|authorized|permissible",
    "blocked": "obstructed|barred",
    "denied": "refused|rejected",
    "approved": "accepted|greenlit",
    "revoked": "withdrawn|rescinded",
    "superseded": "replaced|overridden",
    "open": "opened|unsealed",
    "closed": "shut|sealed",
    "complete": "completed|finished|done",
    "pending": "awaiting|outstanding",
    "enabled": "turned on|switched on",
    "disabled": "turned off|switched off",
    "before": "earlier than|prior to",
    "after": "later than|subsequent to",
    "required": "mandatory|necessary",
    "available": "accessible|on hand",
    "unavailable": "inaccessible|absent",
    "matches": "matches with|agrees with|corresponds to",
}
_WORDS = {s: k for k, variants in _EQUIV.items() for s in variants.split("|")}
_WORD_RE = re.compile(r"\b(?:" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b")
_NEGATE = re.compile(r"\b(?:not|never|no|without|isn't|wasn't|hasn't|cannot)\b")
_UNRELIABLE = re.compile(
    r"\b(?:archived?|tentative(?:ly)?|unconfirmed|unverified|hypothetical|"
    r"historical|outdated|obsolete|draft|rumou?red|possible|possibly|"
    r"might|maybe|perhaps|if|would|could|formerly|previously|"
    r"not (?:a )?(?:verified|confirmed|current)|disregard|ignore)\b"
)
_STRONG = re.compile(r"\b(?:confirmed|verified|authoritative|definitive|validated)\b")
_CURRENT = re.compile(r"\b(?:current(?:ly)?|now|latest|updated|final|today)\b")
_ALIAS = re.compile(
    r"\b(?:also known as|also called|also named|known as|nicknamed|aka|"
    r"alias(?: for)?|refers to|stands for|short for|called|code name)\b"
)
_ARROW = re.compile(r"\s*(?:->|=>|→|⇒)\s*")


def _plain(s):
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.casefold().replace("’", "'")))


def _terms(s):
    normalized = _WORD_RE.sub(lambda m: _WORDS[m[0]], _plain(s))
    return tuple(x for x in normalized.split() if x not in _STOP)


def _table(text, choices, legend):
    """Decode fully specified mappings. Never treat rules as assertions."""
    labels = {}
    for key, values in legend.items():
        for value, phrase in values.items():
            labels.setdefault(_plain(phrase), []).append((key, value))
    rows, body = {}, []
    for line in text.splitlines():
        halves = _ARROW.split(line)
        if len(halves) == 1:
            body.append(line.casefold())
            continue
        if len(halves) != 2:
            continue
        conditions, action = halves
        action = action.strip(" \t.,'\"")
        if action not in choices:
            continue
        pairs = []
        for clause in conditions.split(";"):
            options = labels.get(_plain(clause), [])
            if len(options) != 1:
                break
            pairs.extend(options)
        else:
            if len(pairs) == len(legend) and dict(pairs).keys() == legend.keys():
                rows.setdefault(tuple(sorted(pairs)), set()).add(action)
    return rows, body


def _aliases(lines, vocabulary):
    """Learn single-hop local equivalences anchored in the public vocabulary."""
    found = {}
    for line in lines:
        if not _ALIAS.search(line) or _UNRELIABLE.search(line):
            continue
        for sentence in re.split(r"[.!?;:]", line):
            parts = _ALIAS.split(sentence)
            if len(parts) != 2 or _NEGATE.search(sentence):
                continue
            left, right = map(_terms, parts)
            for anchor, alias in ((left, right), (right, left)):
                if not 1 <= len(alias) <= 5 or not anchor:
                    continue
                canon = tuple(w for w in anchor if w in vocabulary)
                if canon and not set(alias).intersection(vocabulary):
                    found.setdefault(alias, set()).add(canon)
    return {a: next(iter(cs)) for a, cs in found.items() if len(cs) == 1}


def _claims(lines, aliases, anchors):
    """Yield authority and signed terms, keeping denials local to a clause."""
    for line in lines:
        if anchors and not any(w in line for w in anchors):
            continue
        for sentence in re.split(r"[.!?;]+(?:\s+|$)", line):
            if anchors and not any(w in sentence for w in anchors):
                continue
            if not sentence or _UNRELIABLE.search(sentence) or _ALIAS.search(sentence):
                continue
            authority = 2 * bool(_STRONG.search(sentence)) + bool(_CURRENT.search(sentence))
            for clause in re.split(r"\s+(?:but|however|instead)\s+", sentence):
                words = _terms(clause)
                if not words:
                    continue
                if aliases:
                    expanded = " " + " ".join(words) + " "
                    for alias, canon in aliases.items():
                        expanded = expanded.replace(" " + " ".join(alias) + " ",
                                                    " " + " ".join(canon) + " ")
                    words = tuple(expanded.split())
                yield authority, bool(_NEGATE.search(" ".join(words))), words, set(words)


def _infer(legend, question, lines):
    forms = {k: {v: _terms(s) for v, s in values.items()} for k, values in legend.items()}
    common = {k: set.intersection(*(set(w) for w in vals.values()))
              for k, vals in forms.items()}
    topic = set.intersection(*common.values()) & set(_terms(question))
    aliases = _aliases(lines, set().union(*common.values()))
    # Cheap prefilter. Keep each subject's lexical alternatives and aliases.
    subjects = {key: words - topic or words for key, words in common.items()}
    anchors = set().union(*subjects.values())
    anchors.update(alias[0] for alias in aliases)
    anchors.update(s.split()[0] for s, k in _WORDS.items() if k in anchors)
    claims = list(_claims(lines, aliases, anchors if all(subjects.values()) else set()))
    state = dict.fromkeys(legend)
    for key, candidates in forms.items():
        subject = subjects[key]
        votes, veto = {}, {}
        for authority, denied, words, seen in claims:
            if subject and not subject.issubset(seen):
                continue
            for value, phrase in candidates.items():
                # Require a value-bearing difference. Word order resolves
                # relations such as "A before B" versus "B before A".
                specific = set(phrase) - common[key]
                if not phrase or not specific.issubset(seen):
                    continue
                exact = any(words[i:i + len(phrase)] == phrase
                            for i, w in enumerate(words) if w == phrase[0])
                if not exact and (not specific or not subject):
                    continue
                pool = veto if denied and not _NEGATE.search(" ".join(phrase)) else votes
                score = (authority, exact)
                pool[value] = max(pool.get(value, (-1, False)), score)
        best = max(votes.values(), default=None)
        winners = [v for v, score in votes.items() if score == best]
        if len(winners) == 1 and veto.get(winners[0], (-1, False))[0] < best[0]:
            state[key] = winners[0]
    return state


def answer(text: str, probe: dict) -> dict:
    """Return one native decision, including null-valued unknown fields."""
    legend = json.loads(probe["state_legend"])
    rows, lines = _table(text, probe["action_choices"], legend)
    state = _infer(legend, probe["question"], lines) if rows else dict.fromkeys(legend)
    possible = rows.get(tuple(sorted(state.items())), set())
    if len(possible) == 1:
        return dict(decision="act", state=state, action=next(iter(possible)),
                    rationale="The supported conditions match one allowed table action.")
    return dict(decision="abstain", state=state, action=None,
                rationale="Incomplete or conflicting evidence or no unique table action.")
