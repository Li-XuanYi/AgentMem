"""Post-hoc diagnostic: two dormant installations while earlier concepts persist."""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import sys
import json

import numpy as np

from .bank import Bank
from .bench import load, DOMAINS
from .learn import Writer, Reader, fit
from .study import Binding, D


def install(bank, budget, layer, base, model, x, earlier):
    read = model.reader(x)
    active = [model.pos[r] for r in layer.program.rules]
    prior_scores = read.scores((0, {model.pos[r]: (s, 0) for r, s in earlier.items()}))
    local = Reader(prior_scores, read.contrib[active])
    if bank is None:
        state = layer.start()
        for event in x.history[-base:]:
            state = layer.step(state, event, False)
        other = state
    else:
        state, other, _ = bank.evaluate(budget, layer.eligible, layer,
                                       lambda z: local.challenge(z, budget))
    added = {layer.program.rules[j]: sign for j, (sign, _) in state[1].items()}
    factual, alt = local.scores(state), local.scores(other)
    return int(factual.argmax()), int(alt.argmax()), earlier | added


def rollout(x, models, layers, rng, totals):
    old, middle, final = models
    bank = Bank(256, D, 2, 4, rng)
    size = min(len(x.history), bank._raw.maxlen)
    old_state = old.start()
    for e in x.history:
        old_state = old.step(old_state, old.updates(e), False)
        bank.write(e)
    stable = {old.rules[j]: s for j, (s, _) in old_state[1].items()}
    first, altered, current = install(bank, 1, layers[0], None, middle, x, stable)
    budget = 3 if first != altered else 1
    new, alternate, _ = install(bank, budget, layers[1], None, final, x, current)
    _, _, recent = install(None, 1, layers[0], size, middle, x, stable)
    window, _, _ = install(None, 1, layers[1], size, final, x, recent)
    read = final.reader(x)
    baseline = int(old.reader(x).scores(old_state).argmax())
    inherited = int(read.scores((0, {final.pos[r]: (s, 0) for r, s in stable.items()})).argmax())
    complete = int(read.scores(final.stream(x.history)).argmax())
    latest = int(read.scores(final.stream(x.history[-size:])).argmax())
    totals.update(installs=2, requested=1+budget, expanded=int(budget == 3),
                  changed=int(new != alternate), retained=size)
    return dict(old=baseline, earlier_new_head=inherited, first=first, adaptive=new,
                persistent_recent=window, only_recent=latest, full=complete)


def study(root, repeats=4):
    numbers = defaultdict(Counter)
    cost = Counter()
    rng = Random(957)
    for domain in DOMAINS:
        data, _ = load(root, domain)
        for fold in range(5):
            models, layers = [], []
            for n in (2, 3, 4):
                train = [tuple(zip(p.x, p.y)) for p in data if 0 < (p.fold - fold) % 5 <= n]
                model = fit(train)
                model.pos = {r: j for j, r in enumerate(model.rules)}
                if models:
                    assert set(models[-1].rules) <= set(model.rules)
                    diff = [r for r in model.rules if r not in models[-1].pos]
                    layers.append(Binding(Writer(diff)))
                models.append(model)
            cost.update(fits=1, protected=len(models[0].rules), final=len(model.rules),
                        sum_model_bytes=sum(m.size() for m in models))
            for pair in data:
                if pair.fold != fold:
                    continue
                for _ in range(repeats):
                    outputs = [rollout(x, models, layers, rng, cost) for x in pair.x]
                    for mode in outputs[0]:
                        z = [y[v[mode]] for v, y in zip(outputs, pair.y)]
                        old = [y[v["old"]] for v, y in zip(outputs, pair.y)]
                        win = [y[v["persistent_recent"]] for v, y in zip(outputs, pair.y)]
                        numbers[mode].update(pairs=int(all(z)), arms=sum(z),
                                             long_pairs=int(all(z) and pair.distance >= 20),
                                             fixed=sum(a > b for a, b in zip(z, old)),
                                             broken=sum(a < b for a, b in zip(z, old)),
                                             better_window=sum(a > b for a, b in zip(z, win)),
                                             worse_window=sum(a < b for a, b in zip(z, win)))
    return dict(repeats=repeats, cost=cost, counts=numbers)


if __name__ == "__main__":
    result = study(Path(sys.argv[1]))
    Path(__file__).with_name("rolling.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(result["cost"], result["counts"])
