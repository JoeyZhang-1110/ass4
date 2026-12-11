"""Bayesian Optimisation with the `bayesian-optimization` package (bayes_opt >= 3.0).

Search space: log2(B) in [4, 10] (continuous, B = round(2 ** x), so the GP models a smooth log-B axis) and
act in {relu, sigmoid, tanh} (bayes_opt's native categorical parameter: one-hot inside the GP, the acquisition
optimiser only proposes valid categories). Acquisition: UCB (package default, kappa annealed). Duplicate points
are allowed because many log2(B) values round to the same integer B.
"""
import warnings

import numpy as np
from bayes_opt import BayesianOptimization, acquisition

ACTS = ("relu", "sigmoid", "tanh")


def to_B(x):
    return int(min(max(round(2 ** float(x)), 16), 1024))


def run_bo(fitness_fn, init_points=5, n_iter=20, seed=0, kappa=2.576, verbose=2):
    trace = []

    def f(log2B, act):
        B = to_B(log2B)
        y = float(fitness_fn(B, act))
        trace.append({"iter": len(trace) + 1, "log2B": float(log2B), "B": B, "act": act, "target": y})
        return y

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # "non-float parameters are experimental"
        opt = BayesianOptimization(f, {"log2B": (4.0, 10.0), "act": ACTS}, random_state=seed, verbose=verbose,
                                   allow_duplicate_points=True,
                                   acquisition_function=acquisition.UpperConfidenceBound(kappa=kappa, random_state=seed))
        opt.maximize(init_points=init_points, n_iter=n_iter)
    best = opt.max
    return {"trace": trace, "best": {"B": to_B(best["params"]["log2B"]), "act": best["params"]["act"],
                                     "fitness": float(best["target"]), "log2B": float(best["params"]["log2B"])},
            "optimizer": opt}


def gp_posterior(opt, act, grid=None):
    """Posterior mean/std of the fitted GP along log2(B) for one activation (for the slice plot)."""
    grid = np.linspace(4, 10, 121) if grid is None else grid
    space = opt.space
    # params_to_array already returns the GP's internal encoding: [log2B, one-hot(act)]
    X = np.array([np.asarray(space.params_to_array({"log2B": g, "act": act}), dtype=float) for g in grid])
    gp = opt._gp
    mu, sd = gp.predict(X, return_std=True)
    return grid, mu, sd
