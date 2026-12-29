"""Discover extra actors and multi-endpoint templates from an unlabelled source."""
from itertools import chain, product
from math import prod
import re

from .ports import ANCHOR, brute, match, solutions, solve


def parse_training(stories, lex, side, policy):
    suffix = {}
    for sentence, (r, t, a, x) in lex.sentences():
        suffix[sentence[len(a):-1]] = r, t, x
    seen = [s.strip() for story in stories for s in story.split(".") if s.strip()]
    people = {s.split()[0] for s in seen if s[len(s.split()[0]):] in suffix}
    templates = set()
    keys = lex.sides[side]

    def shape(sentence):
        words = sentence.split()
        arguments = [i for i, w in enumerate(words) if w in people]
        fields = [i for i, w in enumerate(words) if w in keys]
        if len(arguments) != 2 or len(fields) != 1:
            raise ValueError("expected two endpoints and one key")
        left, right = [words[i] for i in arguments]
        x = words[fields[0]]
        words[arguments[0]], words[arguments[1]], words[fields[0]] = "{0}", "{2}", "{1}"
        return " ".join(words), left, right, x

    for sentence in sorted(set(seen)):
        if sentence[len(sentence.split()[0]):] not in suffix:
            templates.add(shape(sentence)[0])
    templates = sorted(templates)
    episodes = []
    for story in stories:
        events = []
        for s in story.split("."):
            s = s.strip()
            if not s:
                continue
            a = s.split()[0]
            plain = suffix.get(s[len(a):])
            if plain:
                r, t, x = plain
                events.append(None if r != side else (x, (a,), ANCHOR, policy[t] == "live"))
            else:
                pattern, a, b, x = shape(s)
                events.append((x, (a, b), templates.index(pattern), True))
        episodes.append(events)
    return templates, episodes, len(people)


def paths(episodes, permutation=0, adjacent=False):
    for events in episodes:
        opened = {}
        for j, row in enumerate(events):
            if not row:
                continue
            key, args, t, active = row
            if t != ANCHOR and permutation >> t & 1:
                args = args[::-1]
            path = []
            if key in opened:
                before, u, old, path = opened.pop(key)
                if adjacent and j != before+1:
                    if path:
                        yield path
                    path = []
                else:
                    v = 2*t if t != ANCHOR else ANCHOR
                    path.append((u, v, match(old, args)))
            if active:
                opened[key] = j, 2*t+1 if t != ANCHOR else ANCHOR, args, path
            elif path:
                yield path
        for _, _, _, path in opened.values():
            if path:
                yield path


def infer_roles(episodes, names):
    width = (2,)*(2*len(names))
    report = {}
    for perm in range(1 << len(names)):
        ps = list(paths(episodes, perm))
        edges = list(chain.from_iterable(ps))
        close = list(chain.from_iterable(paths(episodes, perm, True)))
        tests = dict(full=edges, adjacent=close,
                     anchored=[e for e in edges if ANCHOR in e[:2]],
                     indirect=[e for e in edges if ANCHOR not in e[:2]])
        answers = {}
        for tag, group in tests.items():
            sol = solutions(width, group)
            assert sol == brute(width, set(group))
            answers[tag] = dict(edges=len(group), programs=len(sol),
                                slots=[sorted({v[i] for v in sol}) for i in range(len(width))])
        solved = solutions(width, edges)
        if len(solved) != 1:
            raise ValueError("role assignment ambiguous or impossible")
        trace, visited = {}, set()
        for count, edge in enumerate(edges, 1):
            if edge in visited:
                continue
            visited.add(edge)
            n = prod(map(len, solve(width, visited)))
            if n not in trace:
                trace[n] = count
        results = dict(sets=answers, rule=list(next(iter(solved))), distinct=len(set(edges)),
                       first={str(k): v for k, v in trace.items()},
                       anchors=sum(ANCHOR in e[:2] for e in edges))
        report[str(perm)] = results
    return report


def merged_parser(lex, side, names):
    # Generated only from the two old corpora. Match within a bounded suffix at each period.
    lookup = dict(lex.sentences())
    for i, pattern in enumerate(names):
        for a, b, x in product(lex.centers, lex.centers, lex.sides[side]):
            if a != b:
                lookup[pattern.format(a, x, b)+"."] = (2, i, (a, b), x)
    span = max(map(len, lookup))
    pattern = re.compile(r"\b(?:"+"|".join(re.escape(k) for k in lookup)+r")\Z")
    def scan(text):
        start = 0
        for stop in re.finditer(r"\.", text):
            end = stop.end()
            part = text[max(start, end-span-1):end]
            m = pattern.search(part, max(0, len(part)-span))
            if m:
                yield lookup[m.group()]
            start = end
    return scan
