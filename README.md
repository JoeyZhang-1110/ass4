# Assignment 4 – AutoML: Genetic Algorithm and Bayesian Optimisation

Tunes the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {ReLU, sigmoid, tanh} of an MLP
(784-128-10, plain mini-batch SGD, η = 0.05) on the **digit** subset (labels 0–9) of the Federated EMNIST data,
maximising the **validation macro-F1** (80/20 stratified split of the training file). The test file is used
only for the final evaluation. The report is `report/report.pdf`.

## Setup

```bash
pip install -r requirements.txt
```

Put the Canvas data in `data/`: either `train_X.npy, train_y.npy, test_X.npy, test_y.npy`, or the Assignment 3
files `train_data.npy, test_data.npy` (pooled over clients, digits kept automatically). Data is not committed.

## Run (in this order)

| Command | What it does | Output |
|---|---|---|
| `python -m experiments.run_search ga` | Part 1: GA (pop 10, 10 generations, 4 children/gen) | `results/ga.json`, progress printed per generation |
| `python -m experiments.run_search bo` | Part 2: bayes_opt (5 random + 20 UCB iterations), progress table printed | `results/bo.json` |
| `python -m experiments.run_search grid` | 39-point ground-truth grid (validation only, not used for selection) | `results/grid.json` |
| `python -m experiments.run_search final` | Retrain GA / BO picks on train+val, training F1 per epoch, test F1 (3 seeds) | `results/final.json` |
| `python -m validation.run_validation [IDs]` | 16 validation experiments (see `validation/README.md`) | `results/validation.json` |
| `python -m experiments.plots` | All figures | `results/figures/*.png` |
| `python report/build_report.py` | Builds the report from the JSON files (needs pandoc + Edge/Chrome) | `report/report.pdf` |

`ga`, `bo` and `grid` can run in parallel. Every training run is cached in `results/cache/` keyed by
(B, activation, seed, split, training settings), so re-running is instant and every number is reproducible;
delete that folder to recompute from scratch.

## Layout

```
automl/core.py   data loading (digits, inversion fix, 80/20 split), MLP, SGD training to convergence, objective, final fit
automl/ga.py     GA from scratch: 10-bit log-scale B + activation gene, roulette, one-point crossover, age-based replacement
automl/bo.py     bayes_opt wrapper: log2(B) continuous + categorical activation
experiments/     run_search.py (ga | bo | grid | final), plots.py
validation/      run_validation.py, README.md
report/          build_report.py, style.css, report.pdf
```
