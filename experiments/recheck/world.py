"""Controlled workload. Only a prefix is scheduled by the learner."""

from configparser import ConfigParser, ExtendedInterpolation
from random import Random


def config():
    ini = ConfigParser(interpolation=ExtendedInterpolation())
    ini.read_string("[DEFAULT]\nrule=2\n[unit]\n[app]\nanswer=${unit:rule}\n")
    return ini


def apply(ini, op):
    if op == 6:
        ini.remove_option("unit", "rule")
    else:
        ini.set("unit" if op >= 3 else "DEFAULT", "rule", str(op % 3))


def mode(ini):
    return int(ini.get("app", "answer"))


def result(rule, initial, count, last):
    return (initial, last, initial ^ (count & 1))[rule]


def attempt(rng, rule, policy, n):
    u = rng.getrandbits(1)
    state = u
    ones = last = 0
    a, b = policy.a, policy.b
    for _ in range(n):
        last = rng.getrandbits(1)
        ones += last
        state = a[b[state]] if last else b[a[state]]
    return policy.read(state) == result(rule, u, ones, last)


class Trials:
    def __init__(self, seed):
        self.order = list(range(7))
        Random(seed).shuffle(self.order)
        self.rng = Random(seed + 973)
        self.blocks = 0

    def prepare(self, word):
        # Cache deterministic external configuration, never the random tail.
        ini = config()
        for e in word:
            apply(ini, self.order[e])
        rule = mode(ini)

        def score(policy):
            n = self.rng.randint(1, 10)
            self.blocks += n
            return attempt(self.rng, rule, policy, n)

        return score
