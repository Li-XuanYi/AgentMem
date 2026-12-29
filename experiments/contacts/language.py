"""Infer a two-relation event language from raw, short, unlabelled texts."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
import re


@dataclass(frozen=True)
class Lexicon:
    centers: tuple
    sides: tuple
    patterns: tuple

    def sentences(self):
        for n, (side, pattern) in enumerate(self.patterns):
            for a, b in product(self.centers, self.sides[side]):
                yield pattern.format(a, b)+".", (side, n, a, b)

    def parser(self):
        lookup = dict(self.sentences())
        if len(lookup) != sum(1 for _ in self.sentences()):
            raise ValueError("overlapping grammar")
        # A match never crosses a full stop. A bounded tail suffices at each stop.
        span = max(map(len, lookup))
        pattern = re.compile(r"\b(?:"+"|".join(re.escape(k) for k in lookup)+r")\Z")
        def scan(text):
            start = 0
            for stop in re.finditer(r"\.", text):
                end = stop.end()
                part = text[max(start, end-span-1):end]
                match = pattern.search(part, max(0, len(part)-span))
                if match:
                    yield lookup[match.group()]
                start = end
        return scan

    def program(self, side, modes):
        return json.dumps([self.centers, self.sides, self.patterns, side,
                           [modes.get(i) for i in range(len(self.patterns))]],
                          separators=(",", ":")).encode()


def induce(texts):
    sentences = {tuple(s.strip().split()) for text in texts for s in text.split(".") if s.strip()}
    contexts = defaultdict(set)
    for words in sentences:
        for j, token in enumerate(words):
            contexts[words[:j]+(None,)+words[j+1:]].add(token)
    groups = {}
    for tokens in contexts.values():
        if len(tokens) < 2:
            continue
        all_tokens = set(tokens)
        for token in tokens:
            all_tokens.update(groups.get(token, ()))
        for token in all_tokens:
            groups[token] = tuple(sorted(all_tokens))
    relations = defaultdict(set)
    for words in sentences:
        positions = [i for i, w in enumerate(words) if w in groups]
        if len(positions) < 2:
            raise ValueError("expected at least two variable positions")
        a, b = positions[0], positions[-1]
        s = list(words)
        s[a], s[b] = "{0}", "{1}"
        relations[groups[words[a]], groups[words[b]]].add(" ".join(s))
    if len(relations) != 2 or len({k[0] for k in relations}) != 1:
        raise ValueError("not a two-edge star with a common first argument")
    centers = next(iter(relations))[0]
    sides = tuple(sorted(k[1] for k in relations))
    patterns = tuple(sorted((sides.index(b), p) for (_, b), ps in relations.items() for p in ps))
    return Lexicon(centers, sides, patterns)


def argument(words, choices):
    possible = [t for t in words if t in choices]
    return possible[0] if len(possible) == 1 else None


class Memory:
    """Persistent state is one byte array. Values are one-based. Zero means unknown."""
    def __init__(self, lex, side, policy):
        self.lex, self.side, self.policy = lex, side, policy
        self.keys, self.values = lex.sides[side], lex.sides[1-side]
        self.n = len(lex.centers)
        self.width = 2+len(self.values)
        if self.n+len(self.values) > 255:
            raise ValueError("byte code overflow")
        self.raw = bytearray(self.n+len(self.keys)*self.width)

    def cell(self, x):
        return self.n+self.width*self.keys.index(x)

    def change(self, p, value):
        if value and value != self.raw[p+1]:
            self.raw[p+1+value] = self.raw[p+1]
            self.raw[p+1] = value

    def write(self, event):
        side, t, a, x = event
        j = self.lex.centers.index(a)
        if side != self.side:
            value = self.values.index(x)+1
            self.raw[j] = value
            for p in range(self.n, len(self.raw), self.width):
                if self.raw[p] == j+1:
                    self.change(p, value)
            return
        p = self.cell(x)
        mode = self.policy[t]
        self.raw[p] = j+1 if mode == "live" else 0
        if mode == "free" or not self.raw[j]:
            self.raw[p+1] = 0
        else:
            self.change(p, self.raw[j])

    def answer(self, task, question):
        words = re.findall(r"\w+", question)
        if task in (2, 3):
            x = argument(words, self.keys)
            b = argument(words, self.values) if task == 3 else None
            if x is None or (task == 3 and b is None):
                return ""
            j = self.cell(x)+1+(0 if task == 2 else 1+self.values.index(b))
            value = self.raw[j]
            return self.values[value-1] if value else ""
        a = argument(words, self.lex.centers)
        if a is None:
            return ""
        matches = [x for x in self.keys if self.raw[self.cell(x)] == self.lex.centers.index(a)+1]
        if task == 7:
            return ("none", "one", "two", "three")[len(matches)]
        if task == 8:
            return ",".join(matches) or "nothing"
        raise ValueError("unknown read operation")


def infer(lex, side, policy, events, task, question):
    state = Memory(lex, side, policy)
    for event in events:
        state.write(event)
    return state.answer(task, question)
