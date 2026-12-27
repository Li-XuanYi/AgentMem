"""Offline CookieJar task. Only K, Q, initial, step and answer define the black box."""

from collections import Counter
from collections.abc import Iterable, Iterator
from email.message import Message
from http.cookiejar import CookieJar
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
from urllib.request import Request


K = 7
Q = 4
initial = 0
_STATES = range(9)
_COUNT = 256
_LENGTH = 1024
_SEED = 29001


def step(state: int, event: int) -> int:
    """Project the two live values onto ternary digits (absent, A, B)."""
    root, lab = divmod(state, 3)
    return (3 * root + 2, 3 + lab, 3 * root, state, 6 + lab, lab, 3 * root + 1)[event]


def answer(state: int, query: int) -> int:
    """Check membership, including both copies when paths overlap."""
    root, lab = divmod(state, 3)
    value = 1 + query % 2
    return int(root == value or (query >= 2 and lab == value))


def streams(
    count: int = _COUNT, length: int = _LENGTH, seed: int = _SEED
) -> Iterator[tuple[int, ...]]:
    """Use one generator across all streams, with a fresh jar per stream."""
    rng = Random(seed)
    for _ in range(count):
        yield tuple(rng.randrange(K) for _ in range(length))


# Ground truth uses only the public interfaces for extracting and sending cookies.
_ORIGIN = "https://jar.example.invalid"
_READ_PATHS = ("/laboratory", "/lab/report")
_HEADERS = (
    "tone=B; Path=/lab",
    "tone=A; Path=/",
    "tone=gone; Max-Age=0; Path=/lab",
    "tone=A; Path=/; Domain=else.invalid",
    "tone=B; Path=/",
    "tone=gone; Max-Age=0; Path=/",
    "tone=A",
)


class _Response:
    def __init__(self, header: str):
        self.headers = Message()
        self.headers["Set-Cookie"] = header

    def info(self) -> Message:
        return self.headers


_RESPONSES = tuple(map(_Response, _HEADERS))


def _replay(events: Iterable[int]) -> CookieJar:
    jar = CookieJar()
    origin = Request(_ORIGIN + "/lab/set")
    for event in events:
        jar.extract_cookies(_RESPONSES[event], origin)
    return jar


def _read(jar: CookieJar) -> tuple[int, ...]:
    answers = []
    for path in _READ_PATHS:
        request = Request(_ORIGIN + path)
        jar.add_cookie_header(request)
        pairs = request.get_header("Cookie", "").split("; ")
        answers.extend(int(pair in pairs) for pair in ("tone=A", "tone=B"))
    return tuple(answers)


def real_answers(events: Iterable[int]) -> tuple[int, ...]:
    return _read(_replay(events))


def _check_jar(jar: CookieJar, state: int) -> tuple[int, ...]:
    # Compare live values as well as reads. Two different jars can have the same reads.
    expected = sorted(
        (path, "tone", ("", "A", "B")[digit])
        for path, digit in zip(("/", "/lab"), divmod(state, 3))
        if digit
    )
    actual = sorted((cookie.path, cookie.name, cookie.value) for cookie in jar)
    observed = _read(jar)
    predicted = tuple(answer(state, q) for q in range(Q))
    if actual != expected or observed != predicted:
        raise AssertionError((state, actual, expected, observed, predicted))
    return observed


def validate() -> dict:
    """Exercise every projected starting state, then each possible next event."""
    for state in _STATES:
        root, lab = divmod(state, 3)
        prefix = ((), (1,), (4,))[root] + ((), (6,), (0,))[lab]
        _check_jar(_replay(prefix), state)
        for event in range(K):
            _check_jar(_replay((*prefix, event)), step(state, event))
    return {
        "starting_states": len(_STATES),
        "transitions": len(_STATES) * K,
        "query_checks_including_starts": len(_STATES) * (1 + K) * Q,
    }


def _ledger(events: Iterable[int]) -> tuple[int, ...]:
    """A hand-coded rule with two 2-bit fields. Codes 0/1/2/3 mean unseen/A/B/deleted."""
    root = lab = 0
    for event in events:
        if event in (1, 4, 5):
            root = {1: 1, 4: 2, 5: 3}[event]
        elif event in (0, 2, 6):
            lab = {0: 2, 2: 3, 6: 1}[event]
    return (int(root == 1), int(root == 2), int(1 in (root, lab)), int(2 in (root, lab)))


def _run(state: int, events: Iterable[int]) -> int:
    for event in events:
        state = step(state, event)
    return state


def _prior(length: int) -> list[int]:
    """Count uniform discarded prefixes exactly, including the empty initial state."""
    counts = [int(s == initial) for s in _STATES]
    for _ in range(length):
        updated = [0] * len(counts)
        for state, n in enumerate(counts):
            for event in range(K):
                updated[step(state, event)] += n
        counts = updated
    return counts


def _window_decoders(length: int, width: int) -> tuple[dict, dict]:
    """Given only the public position and suffix, optimize two different losses."""
    prior = _prior(length - width)
    total = sum(prior)
    decoders = {}
    correct_bits = correct_vectors = 0
    for suffix in product(range(K), repeat=width):
        votes = Counter()
        for state, n in enumerate(prior):
            final = _run(state, suffix)
            votes[tuple(answer(final, q) for q in range(Q))] += n
        ones = [sum(n * bits[q] for bits, n in votes.items()) for q in range(Q)]
        marginal = tuple(int(2 * n > total) for n in ones)
        joint = min(votes, key=lambda bits: (-votes[bits], bits))
        decoders[suffix] = (marginal, joint)
        correct_bits += sum(max(n, total - n) for n in ones)
        correct_vectors += votes[joint]
    return decoders, {
        "query_accuracy": correct_bits / (Q * K**length),
        "all_correct_rate": correct_vectors / K**length,
    }


def audit(count: int = _COUNT, length: int = _LENGTH, seed: int = _SEED) -> dict:
    """Check direct CookieJar outcomes and score all controls on the same histories."""
    if count < 1 or length < 2:
        raise ValueError("Need positive count and length >= 2")
    checks = validate()
    windows = {w: _window_decoders(length, w) for w in (1, 2)}
    scores = {}

    def score(method, truth, bits, joint):
        row = scores.setdefault(method, {"correct_queries": 0, "all_correct_streams": 0})
        row["correct_queries"] += sum(a == b for a, b in zip(bits, truth))
        row["all_correct_streams"] += int(joint == truth)

    for events in streams(count, length, seed):
        truth = _check_jar(_replay(events), _run(initial, events))
        ledger = _ledger(events)
        score("ledger_4bit", truth, ledger, ledger)
        for width, (decoders, _) in windows.items():
            suffix = events[-width:]
            replay = _ledger(suffix)
            score(f"replay_{width * 4}bit", truth, replay, replay)
            score(f"bayes_{width * 4}bit", truth, *decoders[suffix])
    for row in scores.values():
        row["query_accuracy"] = row["correct_queries"] / (Q * count)
        row["all_correct_rate"] = row["all_correct_streams"] / count
    return {
        "python": platform.python_version(),
        "exhaustive": checks,
        "streams": {
            "count": count, "length": length, "seed": seed,
            "set_cookie_events": count * length, "query_checks": count * Q,
            "simulator_mismatches": 0,
        },
        "empirical": scores,
        "uniform_bayes_optima": {f"{4 * w}bit": expected for w, (_, expected) in windows.items()},
    }


if __name__ == "__main__":
    output = Path(__file__).with_name("cookies.json")
    output.write_text(json.dumps(audit(), indent=2) + "\n", encoding="utf-8")
