# Validation experiments

Run all: `python -m validation.run_validation` (≈ 5 min on a GPU once `results/grid.json`, `ga.json`, `bo.json`
exist). Run a subset: `python -m validation.run_validation G2 B1 O3`. Results (prediction, measurement,
PASS/FAIL) are merged into `results/validation.json`; `VAL_OUT=other.json` writes elsewhere (for parallel runs).

Every test states its prediction before it runs. Most algorithm tests use a **synthetic objective with a known
optimum**, `s(B, act) = A[act] − 0.08 (log2 B − log2 B*)²`, so that "did the algorithm find the optimum" has an exact
answer and can be repeated over 20–60 seeds in seconds. The O-tests use the real training objective.

| ID | What it does | How it validates |
|---|---|---|
| EDGE | B clamping (3, 15.6, 5000, B > n), inverted images, F1 with absent classes, collapse (η=50) and overflow (η=1e30), cache identity, all-zero roulette, mutation validity | each edge case gives the documented output |
| G1 | decodes all 1024 bit strings | range [16,1024], monotone, equal number of codes per octave (log scale), round-trip error < 0.5 % |
| G2 | 200 000 roulette spins on known fitness vectors | χ² test vs f/Σf; windowed frequencies vs (f−min+ε)/Σ; NaN / negative / equal fitness → uniform |
| G3 | 20 000 one-point crossovers | gene conservation per locus, prefix/suffix structure, cut ~ U{1..10} (χ²), identical parents → clone |
| G4 | plants the global optimum in a population of bad individuals, no variation | age-based replacement must remove it after ≤ 3 generations; mean lifespan = N / n_off = 2.5 |
| G5 | 60 GA runs on the synthetic landscape, then with the optimum moved (B* 48→700, ReLU→tanh) | GA output follows the optimum; regret vs random search with the same budget is reported |
| G6 | selection only (no crossover / mutation), 40 seeds | takeover of the initial best: windowed roulette > raw roulette > neutral drift (constant fitness) |
| G7 | constant fitness (no signal) vs real signal | without signal the population's true quality does not improve; with signal it does |
| B1 | 20 BO runs per landscape (same two landscapes as G5) | BO finds B* within ±0.5 octave and the right activation; regret < random search (Wilcoxon) |
| B2 | BO determinism and domain | same seed → identical trace; integer B in [16,1024], valid activations; flat objective does not crash |
| O1 | same (B, act) retrained with 3 seeds, 4 configs | noise floor σ of the objective |
| O2 | training labels shuffled | val F1 must fall to chance (≈ 0.1) |
| O3 | ground-truth grid (39 configs) | theory: F1 decreases with B at fixed η / epoch cap (Spearman ρ < −0.5); sigmoid hurt most at large B |
| O4 | selected config retrained with 3× patience and 2× epoch cap | val F1 changes < 0.01 → objective is "F1 at convergence" |
| O5 | mini GA + BO with `load_test` replaced by a trap | test data never touched during tuning; split exactly 80/20 |
| O6 | GA / BO picks vs grid optimum | within 2σ (σ from O1) of the grid best |
