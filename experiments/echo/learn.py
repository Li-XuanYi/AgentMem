"""Learn from a black box play(word, proposed_action) -> one terminal bit."""

from dataclasses import dataclass
from itertools import combinations, product

from .routing import Unsupported, fit, infer_map, patterns, unify
from .runtime import Program


@dataclass
class Probe:
    writer: int
    reader: int
    inputs: tuple
    tests: tuple
    codes: tuple

    def read(self, ask, word, limit):
        """Synthesize repeated destructive observations by resetting the live part."""
        row = []
        for _ in range(limit+1):
            answers = tuple(ask(word+(p, self.reader)) for p in self.tests)
            if answers not in self.codes:
                raise Unsupported("new response class")
            index = self.codes.index(answers)
            if index == 0:
                return tuple(row)
            row.append(index-1)
            word += (self.tests[0], self.reader)
        raise Unsupported("probe did not terminate within the identification bound")

    def schema(self):
        return self.writer, self.reader, self.inputs, self.tests, self.codes


def shortest(rows):
    for length in range(1, len(rows[0])+1):
        for cols in combinations(range(len(rows[0])), length):
            projected = tuple(tuple(r[c] for c in cols) for r in rows)
            if len(set(projected)) == len(rows):
                return cols, projected
    raise Unsupported("undistinguished payload")


def discover(tokens, reset, live, ask, cause=None):
    """A purportedly irrelevant event leaves a signal after a live overwrite."""
    quiet = [a for a in tokens if all(v == x for x, v in enumerate(live[a]))]
    probes = []
    for a, b in product(quiet, quiet):
        if cause is not None and a != cause:
            continue
        empty = tuple(ask((r, b)) for r in reset)
        sources = {}
        for x in reset:
            signature = tuple(ask((x, a, z, b)) for z in reset)
            sources.setdefault(signature, x)
        if len(sources) < 2:
            continue
        if empty in sources:
            raise Unsupported("empty and present give the same experimental response")
        columns, codes = shortest((empty, *sources))
        probes.append(Probe(a, b, tuple(sources.values()), tuple(reset[i] for i in columns), codes))
    if len(set(p.writer for p in probes)) < len(probes):
        raise Unsupported("overlapping probes")
    return probes


def characterize(probe, tokens, reset, ask, depth):
    """Derive the latent update and each effect on the visible action."""
    q = len(probe.inputs)
    shapes = [[] for _ in tokens]
    seen = [dict() for _ in tokens]
    checks = []
    for d in range(depth+1):
        # A decision may depend arbitrarily on its first address, so cover it fully.
        tagging = [(i,) for i in range(q)] if d == 1 else patterns(d, q)
        prefixes = [tuple(t for v in values for t in (probe.inputs[v], probe.writer))
                    for values in tagging]
        before = [probe.read(ask, w, d) for w in prefixes]
        if any(len(row) != d for row in before):
            raise Unsupported("unaddressable storage")
        if d:
            # In all experiments each code must have a distinct original column.
            injective = infer_map(tagging, before, q)
            if {i for i, _ in injective} != set(range(d)):
                raise Unsupported("preparation fails to address every position")
        checks.append(len(prefixes))
        for a in tokens:
            maps = []
            for x, init in enumerate(reset):
                after = []
                for w, row in zip(prefixes, before, strict=True):
                    job = w+(init, a)
                    response = ask(job)
                    if row:
                        key = (x, row[0])
                        if seen[a].setdefault(key, response) != response:
                            raise Unsupported("a deeper dependency changes the immediate decision")
                    after.append(probe.read(ask, job, d+1))
                if len({len(row) for row in after}) != 1:
                    raise Unsupported("data-dependent length")
                maps.append(infer_map(before, after, q))
            shapes[a].append(unify(maps))
    tables = [tuple(tuple(table[x, j] for j in range(q)) for x in range(len(reset)))
              for table in seen]
    return [fit(rows) for rows in shapes], tables, checks


def learn(play, n_tokens, n_actions, depth=4, *, jobs=None):
    """No syntax, object list, matching tags, address space or task labels."""
    if depth < 3:
        raise ValueError("use at least three distinguishable depths")
    tokens = range(n_tokens)
    total = [0, 0]

    def ask(word):
        for a in range(n_actions):
            total[0] += 1
            total[1] += len(word)
            if play(word, a):
                return a
        raise Unsupported("no successful action")

    initial = ask(())
    # Discover candidate access words. They must overwrite only the live answer.
    catalog = [ask((a,)) for a in tokens]
    reset = []
    for x in range(n_actions):
        options = [a for a in tokens if catalog[a] == x and
                   all(ask((b, a)) == x for b in tokens)]
        if not options:
            raise Unsupported("no one-command access to a live action")
        reset.append(options[0])
    live = [tuple(ask((s, a)) for s in reset) for a in tokens]
    front = [None for _ in tokens]
    actions = []
    counts = []
    program = Program(initial, live, front, actions, [])

    def extend(p):
        j = len(actions)
        rules, tables, log = characterize(p, tokens, reset, ask, depth)
        for a, table in enumerate(tables):
            if any(y != live[a][x] for x, line in enumerate(table) for y in line):
                if front[a] is not None:
                    raise Unsupported("joint visible dependency")
                front[a] = (j, table)
        actions.append(rules)
        counts.append(log)
        program.probes.append(p.schema())

    trace = []
    if jobs is None:
        for p in discover(tokens, reset, live, ask):
            extend(p)
    else:
        from .credit import locate, predict

        def trial(word, action):
            total[0] += 1
            total[1] += len(word)
            return play(word, action)

        for word in jobs:
            word = tuple(word)
            while True:
                action = predict(program, word)[0]
                if trial(word, action):
                    break
                credit = locate(program, reset, word, trial)
                trace.append(credit)
                new = discover(tokens, reset, live, ask, credit["token"])
                if len(new) != 1 or any(x[0] == credit["token"] for x in program.probes):
                    raise Unsupported("the localized defect is not a new independent writer")
                extend(new[0])
    stats = dict(trials=total[0], steps=total[1], tag_patterns=counts)
    if jobs is not None:
        stats["discoveries"] = trace
    return program, stats
