"""Main experiments.

python -m experiments.run_search ga     -> results/ga.json         (Part 1 search)
python -m experiments.run_search bo     -> results/bo.json         (Part 2 search, progress table printed)
python -m experiments.run_search grid   -> results/grid.json       (ground-truth landscape, used only for validation)
python -m experiments.run_search final  -> results/final.json      (train on train+val with GA / BO picks, test F1)
"""
import json
import os
import sys
import time

import numpy as np

from automl import core
from automl.bo import gp_posterior, run_bo
from automl.ga import run_ga

RES = os.path.join(core.ROOT, "results")
os.makedirs(RES, exist_ok=True)
fit = lambda B, act: core.objective(B, act)["best_val_f1"]
GRID_B = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


def ga():
    t = time.time()
    h = run_ga(fit, pop_size=10, n_gen=10, n_off=4, seed=0)
    h["wall_s"] = time.time() - t
    h["best_last_gen"]["best_epoch"] = core.objective(h["best_last_gen"]["B"], h["best_last_gen"]["act"])["best_epoch"]
    save("ga.json", h)
    print("GA best (last generation):", h["best_last_gen"], "best ever:", h["best_ever"])


def bo():
    t = time.time()
    r = run_bo(fit, init_points=5, n_iter=20, seed=0)
    out = {"trace": r["trace"], "best": r["best"], "wall_s": time.time() - t}
    out["best"]["best_epoch"] = core.objective(r["best"]["B"], r["best"]["act"])["best_epoch"]
    out["posterior"] = {}
    for a in core.ACTS:
        try:
            g, mu, sd = gp_posterior(r["optimizer"], a)
            out["posterior"][a] = {"x": g.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}
        except Exception as e:  # posterior is only for a plot
            print("posterior failed", a, e)
    save("bo.json", out)
    print("BO best:", out["best"])


def grid():
    out = {}
    for a in core.ACTS:
        for B in GRID_B:
            r = core.objective(B, a)
            out[f"{a},{B}"] = {k: r[k] for k in ("B", "act", "best_val_f1", "best_epoch", "epochs_run", "diverged")}
            print(a, B, round(r["best_val_f1"], 4), r["best_epoch"])
    save("grid.json", out)


def final():
    out = {}
    for name in ("ga", "bo"):
        src = json.load(open(os.path.join(RES, f"{name}.json")))
        b = src["best_last_gen"] if name == "ga" else src["best"]
        ep = max(int(b["best_epoch"]), 1)
        # no validation set is left for early stopping, so train for the epoch count at which the
        # 80 % run peaked on validation (edge case: final training has no stopping signal)
        rs = [core.final_fit(b["B"], b["act"], ep, seed=s) for s in range(3)]
        out[name] = {"B": b["B"], "act": b["act"], "epochs": ep, "val_f1_search": b["fitness"],
                     "train_f1": rs[0]["train_f1"], "train_f1_seeds": [r["train_f1"] for r in rs],
                     "test_f1": rs[0]["test_f1"], "test_f1_seeds": [r["test_f1"] for r in rs],
                     "test_acc_seeds": [r["test_acc"] for r in rs], "n_train": rs[0]["n_train"], "n_test": rs[0]["n_test"]}
        print(name, out[name]["B"], out[name]["act"], "epochs", ep, "test F1 seeds", out[name]["test_f1_seeds"])
    save("final.json", out)


if __name__ == "__main__":
    {"ga": ga, "bo": bo, "grid": grid, "final": final}[sys.argv[1]]()
