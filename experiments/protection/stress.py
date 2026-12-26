"""Repeated finite-sample comparisons. Requires the optional studies extra."""

import json
from math import log

import numpy as np

if __package__:
    from .compile_checks import compile_checker, evaluate, truth, words
    from .interrupted import design
else:
    from compile_checks import compile_checker, evaluate, truth, words
    from interrupted import design


def layout(length):
    paths = list(words(length))
    n = len(paths)
    incidence = np.array([[x in h for x in paths] for h in design(length)], float)
    # First arm is a default-only trial. All other trials are interventions.
    left = n * np.linalg.pinv(incidence)
    decode = np.column_stack((-left.sum(axis=1), left))
    assert np.allclose(decode @ np.vstack([np.zeros(n), incidence]), n * np.eye(n))
    return paths, np.vstack([np.zeros(n), incidence]), decode


def population(paths, policy, first_mass, noise):
    # The simulator can integrate out a path never recorded by the learner.
    n = len(paths)
    mass = np.array([first_mass if x[0] == 0 else (1 - first_mass) / 3
                     for x in paths]) * (4 / n)
    advantage = np.array([truth(x) for x in paths]) * (1 - 2 * noise)
    success = (0.5 + (policy - 0.5) * advantage) @ mass
    return mass, advantage, np.clip(success, 0, 1)


def study(name, tables, seeds=32, per_length=262144, first_mass=0.25, noise=0.0):
    """Equal number of training jobs per length, independent of the arm ID."""
    accepted = successes = 0
    errors, worst = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        estimates = {}
        certified = True
        for paths, policy, decode in tables:
            mass, advantage, rates = population(paths, policy, first_mass, noise)
            n = len(paths)
            worst.append(max(policy @ mass))
            if name == "trace":
                # Save the 2t-bit path and the same online assignment bit.
                # Every path takes + with probability 0.9/4 over plans.
                # Estimate the success of each binding separately within a path.
                counts = rng.multinomial(per_length, mass)
                plus = rng.binomial(counts, 0.9 / 4)
                minus = counts - plus
                wp = rng.binomial(plus, (1 + advantage) / 2)
                wm = rng.binomial(minus, (1 - advantage) / 2)
                values = wp / np.maximum(plus, 1) - wm / np.maximum(minus, 1)
                variance_proxy = 1 / np.maximum(plus, 1) + 1 / np.maximum(minus, 1)
                certified &= bool((plus > 0).all() and (minus > 0).all())
            else:
                # Online directions and a uniform threshold have uniform
                # effective arm IDs conditional on each exogenous stop time.
                k = len(policy)
                if name == "online":
                    # Same default assignment probability for every horizon.
                    mix = np.array([0.1] + [0.9 / (k - 1)] * (k - 1))
                    counts = rng.multinomial(per_length, mix)
                elif name == "static":
                    # Knows the stop time in advance and balances per-arm counts.
                    counts = np.full(k, (per_length - per_length // 10) // (k - 1))
                    counts[0] = per_length - counts[1:].sum()
                else:
                    raise ValueError(name)
                wins = rng.binomial(counts, rates)
                values = decode @ (wins / np.maximum(counts, 1))
                variance_proxy = (decode**2) @ (1 / np.maximum(counts, 1))
            bounds = np.sqrt(variance_proxy * log(2 * 84 / 0.05) / 2)
            certified &= bool((counts > 0).all() and (abs(values) > bounds).all())
            estimates.update(zip(paths, values))
            errors.extend((values - advantage) ** 2)
        checker = compile_checker(estimates) if certified else None
        if checker is not None:
            accepted += 1
            successes += evaluate(checker, 16)["success"]
    return dict(method=name, accepted=accepted, seeds=seeds,
                rmse_vs_unweighted_effect=round(float(np.sqrt(np.mean(errors))), 5),
                success_with_last_fallback=(successes + 0.5 * (seeds - accepted)) / seeds,
                max_trial_fraction=round(float(max(worst)), 6))


if __name__ == "__main__":
    tables = [layout(t) for t in (1, 2, 3)]
    for mass, noise in ((0.25, 0.0), (0.25, 0.1), (0.7, 0.0)):
        for method in ("online", "static", "trace"):
            print(json.dumps({"first_mass": mass, "reward_noise": noise,
                              **study(method, tables, first_mass=mass, noise=noise)}))
