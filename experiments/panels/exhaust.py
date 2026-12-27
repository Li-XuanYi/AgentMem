"""Exact comparison with all extreme controllers on short heterogeneous jobs."""

from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from .laws import quality
from .plan import compile_tests, evaluate, scores, stage


MENU = {
    "U": ((F(9, 10), F(1, 10)), (F(1, 10), F(9, 10))),
    "E": ((F(1), F(0)), (F(1, 2), F(1, 2))),
    "M": ((F(4, 5), F(1, 5), F(0)), (F(1, 5), F(2, 5), F(2, 5))),
}


def extreme(schedule):
    states = [((F(1), F(0)), (F(0), F(1)))]
    for key in schedule:
        vertices = MENU[key]
        size = len(states[0][0])
        future = []
        for labels in product(range(len(vertices)), repeat=size):
            table = list(zip(*(vertices[i] for i in labels)))
            for pair in states:
                future.append(tuple(tuple(sum(w*v for w, v in zip(row, col))
                                          for col in table) for row in pair))
        states = future
    result = [quality(pair) for pair in states]
    return len(states), max(r[0] for r in result), max(r[1] for r in result)


def run():
    found = []
    for seq in product(MENU, repeat=3):
        schedule = [stage(MENU[k]) for k in seq]
        count, best_tv, best_j = extreme(seq)
        values = scores(schedule)
        generated_j = quality(evaluate(compile_tests(schedule)))[1]
        generated_tv = quality(evaluate(compile_tests(schedule, len(seq))))[0]
        assert generated_tv == best_tv
        assert max(values)/4 <= generated_j <= best_j
        found.append(dict(order="".join(seq), count=count, best_tv=str(best_tv),
                          best_J=str(best_j), planned_J=str(generated_j),
                          optimum=best_j == generated_j, ratio=float(generated_j/best_j)))
    return dict(schedules=len(found), total=sum(r["count"] for r in found),
                matching=sum(r["optimum"] for r in found),
                worst=min(found, key=lambda r: r["ratio"]), cases=found)


if __name__ == "__main__":
    result = run()
    Path(__file__).with_name("exhaust.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "cases"})
