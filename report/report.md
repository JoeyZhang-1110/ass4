---
title: "Assignment 4 – AutoML: Genetic Algorithm vs. Bayesian Optimisation"
subtitle: "GitHub user **JoeyZhang-1110** · repository **ass4** · <https://github.com/JoeyZhang-1110/ass4>"
---

# 1 Setup and how to run

**Task.** Tune the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {ReLU, sigmoid, tanh} of an MLP
(784 → 128 → 10) trained with plain mini-batch SGD (η = 0.05, no momentum) on the **digit** subset of Federated EMNIST
(labels 0–9 of the Assignment 3 data, pooled over clients). The training file is split 80/20 (stratified, seed 0)
into 7613 training and 1904 validation images; the
1049 test images are loaded by a single function that only the final evaluation calls.
**Black box** f(B, act) = validation macro-F1 *at convergence*: training stops when validation F1 has not improved by
≥ 0.001 for 10 epochs (cap 100 epochs) and the best-epoch weights are kept. Every evaluation is cached on disk by
(B, act, seed, split, settings), so duplicates cost nothing and every number in this report is reproducible.

**Run** (details in `README.md` and `validation/README.md`): `pip install -r requirements.txt`, put the data in `data/`, then
`python -m experiments.run_search ga|bo|grid|final`, `python -m validation.run_validation`, `python -m experiments.plots`,
`python report/build_report.py`. The 16 validation experiments take about 5 minutes on a GPU after the searches.

# 2 Genetic Algorithm (from scratch, numpy only)

**Encoding.** A chromosome has 11 genes: 10 bits v for the batch size, decoded on a **log scale**
B = round(16·2^(6v/1023)) (all-zeros → 16, all-ones → 1024, ≈ 170 codes per octave), plus one integer gene for the
activation. A log scale is used because the landscape changes much more between B = 16 and 64 than between 700 and
1000; a separate categorical gene avoids the invalid fourth code a 2-bit activation encoding would create.
**Roulette rule:** parents are drawn with probability proportional to *windowed* fitness f − min f + 0.001
(an explicit cumulative wheel). Raw F1 values (0.93–0.95) would give almost uniform selection (test G2).
**One-point crossover** (p = 0.9) with a cut uniform in 1..10, so both children always mix both parents;
bit-flip mutation (p = 0.1 per bit) and activation mutation (p = 0.15, re-drawn from the other two).
**Age-based selection:** each generation all individuals age by one, the 4 oldest are removed (random tie-break)
and replaced by the 4 children. Each individual therefore lives N/4 = 2.5 generations on average, *regardless of fitness*.
Population 10, 10 generations, 50 evaluations (40 unique configurations, 4.0 min).

![**Figure 1.** (a) Mean and best fitness of the population per generation. (b) *Non-standard:* GA genealogy. Each dot is an individual at its birth (size ∝ fitness, colour = activation), the faint bar is its lifetime, grey lines connect parents to children. The population moves from large-B sigmoid/ReLU individuals to small-B tanh/ReLU ones; nobody lives longer than 3 generations.](../results/figures/ga_fitness_genealogy.png)

| gen | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 0.860 | 0.880 | 0.883 | 0.883 | 0.896 | 0.906 | 0.908 | 0.915 | 0.915 | 0.927 | 0.934 |
| best | 0.913 | 0.927 | 0.927 | 0.907 | 0.943 | 0.947 | 0.947 | 0.947 | 0.947 | 0.948 | 0.949 |

The mean fitness rises from 0.860 to 0.934 and the best from 0.913 to 0.949.
The best curve can fall (generation 3), because age-based replacement removes the best individual when it gets old;
it recovers when its offspring take over. **Selected (best of the last generation): B = 30, activation = tanh**
(validation F1 0.9487, best epoch 77).

**Final model.** Retrained on all 9517 training images (train + validation) for 77 epochs (the epoch at which the validation
run peaked, since no validation data is left for early stopping), 3 seeds. **Test macro-F1 = 0.9633 ± 0.0032**
(seed 0: 0.9666; accuracy 0.9631). Training F1 per epoch is in Figure 3.

# 3 Bayesian Optimisation (bayes_opt 3.4)

**Setup.** `BayesianOptimization` with parameters log2 B ∈ [4, 10] (continuous; B = round(2^x)) and the activation as
the package's native **categorical** parameter (one-hot inside the GP, so no artificial order relu < sigmoid < tanh),
UCB acquisition (κ = 2.576), 5 random initial points + 20 guided iterations, `allow_duplicate_points=True`
(different x can round to the same B). Total 25 evaluations, 1 s with the cache (the evaluations BO shared with the GA were not retrained).

**Progress output** (bold = new best):

| it | B | act | val F1 | it | B | act | val F1 | it | B | act | val F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 157 | sigmoid | **0.8744** | 10 | 45 | sigmoid | 0.8921 | 19 | 16 | relu | 0.9537 |
| 2 | 536 | sigmoid | 0.7814 | 11 | 124 | relu | 0.9101 | 20 | 16 | relu | 0.9537 |
| 3 | 214 | tanh | **0.8922** | 12 | 30 | relu | 0.9457 | 21 | 16 | relu | 0.9537 |
| 4 | 99 | tanh | **0.8950** | 13 | 16 | relu | **0.9537** | 22 | 16 | relu | 0.9537 |
| 5 | 20 | relu | **0.9506** | 14 | 16 | tanh | 0.9500 | 23 | 16 | relu | 0.9537 |
| 6 | 16 | sigmoid | 0.8978 | 15 | 26 | tanh | 0.9506 | 24 | 16 | relu | 0.9537 |
| 7 | 46 | relu | 0.9450 | 16 | 17 | relu | 0.9522 | 25 | 16 | relu | 0.9537 |
| 8 | 20 | tanh | **0.9516** | 17 | 67 | relu | 0.9297 |  | | |  |
| 9 | 35 | tanh | 0.9469 | 18 | 16 | relu | 0.9537 |  | | |  |

**Final values found: B = 16, activation = relu** (validation F1 0.9537, best epoch 45).
BO found it at iteration 13 and then spent the last 8 evaluations on configurations it had already seen,
mostly the corner B = 16/ReLU: the GP is confident there, and UCB keeps choosing the boundary maximum.

![**Figure 2.** (a) BO progress (grey = random initialisation). (b) *Non-standard:* GP posterior mean ± 2σ along B for each activation after 25 evaluations, with the evaluated points and the ground-truth grid (dotted). The posterior is sharp around the small-B region where BO sampled and wide where it did not; sigmoid is correctly modelled as worse at every B.](../results/figures/bo_progress_posterior.png)

**Final model.** Retrained on train + validation for 45 epochs, 3 seeds: **test macro-F1 = 0.9712 ± 0.0024** (seed 0: 0.9701).

![**Figure 3.** Training macro-F1 per epoch of the final models (train + validation data, 3 seeds; faint = seeds 1, 2).](../results/figures/final_train_f1.png){width=72%}

**GA vs BO.** GA chose (B = 30, tanh), BO chose (B = 16, relu). Both are small batch sizes, and both activations are
non-saturating or zero-centred. On validation they differ by 0.0050, which is about 1.2σ of the seed noise
(σ = 0.0043, O1); the test difference is 0.0079. Within the noise the two choices are equivalent; the
grid optimum is (B = 16, relu, 0.9537), and the top-5 grid points (16/relu, 24/relu, 16/tanh, 24/tanh, 32/tanh) are all
B ≤ 32 with ReLU or tanh.

| | Genetic Algorithm | Bayesian Optimisation |
|---|---|---|
| Pros | No model assumptions; handles categorical/discrete genes natively; population evaluates in parallel; robust to noise and to the corner optimum; explores many regions (Fig. 4: 40 configs) | Very sample-efficient (best found after 13 evaluations); uncertainty estimate shows where the landscape is unknown (Fig. 2b); deterministic given the seed |
| Cons | Many evaluations (50); many hyper-hyperparameters (N, rates, lifespan, scaling); roulette needs fitness windowing; age-based selection can discard the best; on this 2-D problem not better than random search (G5) | GP assumes smoothness and stationary noise; sequential by default; categorical variables are a recent, "experimental" feature; wastes evaluations on duplicates at the boundary; cost grows as O(n³) with evaluations |

# 4 Edge cases and how they were handled

| Edge case | Handling (and where it is checked) |
|---|---|
| Images stored inverted (background = 1, mean pixel 0.96): ReLU at B = 16 gave val F1 0.02 in our first run | invert when the mean pixel > 0.5 → mean 0.039 (EDGE) |
| Assignment 3 file layout (per-client dicts, 62 classes) vs A4 layout `train_X.npy` | loader accepts both; keeps labels 0–9 only |
| B not an integer / outside [16, 1024] / larger than the data (BO proposes reals) | round + clip; never larger than n (EDGE: 15.6→16, 5000→1024, B > n=100 → 100) |
| Last mini-batch smaller than B | kept (dropping it would discard up to B−1 = 1023 images every epoch) |
| Invalid chromosomes | every 10-bit string decodes inside [16, 1024]; activation is a 3-valued gene, mutation can only produce valid values (G1, EDGE) |
| Roulette with zero, negative, NaN or equal fitness | NaN/negative → 0; zero sum → uniform; windowing so close F1 values still give pressure (G2) |
| Crossover cut at 0 or L (children = clones) | cut drawn from 1..10 only (G3) |
| Age-based removal of the best individual | accepted by design (that is age-based selection); the best-ever is also logged; the report uses the best of the last generation as required (G4) |
| Duplicate individuals / BO re-visits | disk cache by configuration → no retraining, identical value (EDGE) |
| Training collapse (dead ReLUs) or overflow (loss = NaN/∞) | collapse yields a low but valid fitness; NaN stops training and returns the best finite F1 (EDGE: η = 50, η = 10³⁰, NaN input) |
| Classes never predicted (macro-F1 undefined) | `zero_division = 0`, all 10 labels always passed (EDGE) |
| Early stopping too early on a plateau (sigmoid, B = 1024 stops at F1 0.28) / "convergence" definition | patience 10 with min Δ = 0.001; checked by retraining the selected configuration with 3× patience (O4) |
| No validation set in the final train+val training | train for the best epoch found during the search |
| Test leakage | test only read by `load_test()`, which the search never calls (O5 trap) |
| Seed noise larger than differences between configurations | measured (O1), used to judge GA vs BO and the grid (O6) |

# 5 Validation: is the tuning correct?

We validate on three levels: (i) each GA operator against its exact definition; (ii) GA and BO on a
**synthetic landscape with a known optimum**, s(B, act) = A(act) − 0.08 (log2 B − log2 B&#42;)², which we then **move**
(B* = 48/ReLU → B* = 700/tanh) to check that the output follows the change; (iii) the real objective against
theory, a noise floor, null tests and an exhaustive 39-point grid. Each prediction was written before running.
**16/16 tests pass.** Two predictions (G2, G6) were wrong in our first version and were revised; this is discussed below.

| ID | Prediction (fixed before running) | Measured |
|--|------------|--------------|
| EDGE<br>PASS | each edge case handled as documented in Section 4 | clamp(3,15.6,16,1024.4,5000; B>n=100) → [16, 16, 16, 1024, 1024, 100]; mean pixel after inversion 0.039; η=50: F1 0.021, no crash; η=1e30 (tanh): F1 0.36, finite; NaN pixel: stopped after 1 epoch, F1 finite; cache hit 0.3 ms, identical |
| G1<br>PASS | all 1024 codes decode inside [16,1024], 0..0->16, 1..1->1024, monotone, equal codes per octave (log scale), round-trip error < 0.5 % | range [16,1024], monotone, codes/octave [167, 173, 171, 171, 171, 170], max round-trip err 0.38% |
| G2<br>PASS | empirical frequencies match f_i/Σf (χ² p > 0.01); raw F1-like fitness (0.93-0.96) gives ~uniform selection; windowed frequencies match (f-min+ε)/Σ; equal / NaN / negative fitness -> uniform | freq [0.0994, 0.2008, 0.3009, 0.3989] vs [0.1, 0.2, 0.3, 0.4] (χ² p=0.45); raw F1-like [0.248, 0.248, 0.25, 0.254]; windowed [0.016, 0.172, 0.328, 0.484] vs [0.016, 0.172, 0.328, 0.484]; NaN/neg → [0.249, 0.25, 0.25, 0.25] |
| G3<br>PASS | children are prefix/suffix swaps, each locus keeps its parental genes, cut ~ U{1..10} (never 0 or 11, so no silent cloning), identical parents -> clone | conservation ✓, prefix/suffix ✓, cut χ² p=0.87, cut 0/11 never, clone ✓ |
| G4<br>PASS | a planted optimum is removed after <= 3 generations although it is the fittest; mean lifespan ≈ N/n_off = 2.5 generations; no age > 3 | planted optimum gone at gen 3, max age 2, mean lifespan 2.43 (theory 2.5) |
| G5<br>PASS | over 60 seeds the last-generation best has the right activation in >= 75 % of seeds and median B near B\* (48, then 700 when the optimum is moved). Secondary: GA regret < random search at equal budget (reported, not required) | B\*=48: median B 49, act hit 80%; moved B\*=700: median B 680, act hit 78%. Regret GA vs random: 0.0046 vs 0.0059 (p=0.21); 0.0085 vs 0.0059 (p=0.56) → **not better** |
| G6<br>PASS | (revised, see text) takeover share of the initial best: windowed > raw roulette + 0.15 > neutral drift (constant fitness) + 0.25 | final share: windowed 0.78, raw 0.40, drift 0.20 |
| G7<br>PASS | with constant fitness the population quality does not improve (\|Δ\| within noise); with the real signal it improves clearly | Δ quality: const -0.026 ± 0.044; real +0.334 ± 0.032 |
| B1<br>PASS | over 20 seeds BO regret < random search; best act correct in >= 90 %; best B within ±0.5 octave of B\* (48 / 700); guided evaluations concentrate on the best activation | B\*=48: median B 48, act 100%, regret 3.5e-06 vs RS 0.0110 (p=6e-05); B\*=700: median B 700, act 100%, regret 8.7e-07 vs 0.0087 (p=1e-06); 82% of guided evals on best act |
| B2<br>PASS | same seed -> identical trace; other seed -> different; every proposal is an integer B in [16,1024] and a valid activation; a flat objective (duplicate targets) does not crash | same seed identical ✓, other seed differs in 13/13 points, B ∈ [16, 1024], flat objective ✓ |
| O1<br>PASS | re-training the same (B, act) with 3 seeds changes val F1 by std < 0.02; differences smaller than ~2σ between configurations are not meaningful | relu,16: 0.9546±0.0011; relu,64: 0.9327±0.0103; tanh,128: 0.8950±0.0015; sigmoid,512: 0.7879±0.0043; mean σ = 0.0043 |
| O2<br>PASS | with permuted labels the objective must drop to chance (macro-F1 ≈ 0.1); otherwise val F1 would measure something other than learning | val F1 0.112 (chance 0.1) |
| O3<br>PASS | with fixed η and an epoch cap, larger B = fewer SGD steps -> F1 falls with B (Spearman ρ < -0.5 for every activation); sigmoid (max derivative 0.25, saturates) suffers most when steps are scarce: ReLU-sigmoid gap larger at B=1024 than at B=16 | relu: ρ=-1.00, F1 0.954→0.860; sigmoid: ρ=-0.99, F1 0.898→0.283; tanh: ρ=-0.99, F1 0.950→0.858; ReLU−sigmoid gap 0.056 (B=16) vs 0.578 (B=1024) |
| O4<br>PASS | training the selected config with 3x patience and 2x epoch cap changes val F1 by < 0.01 (the black box really is 'F1 at convergence') | [30, 'tanh']: 0.9487 (patience 10, 87 ep) vs 0.9527 (patience 30, 164 ep) |
| O5<br>PASS | a GA and a BO run with load_test() replaced by a trap finish without touching it; split is exactly 80/20 | load_test calls during search 0; split [7613, 1904] (val 0.200); identical train/test images 5 |
| O6<br>PASS | both picks are within 2σ (noise floor from O1) of the best of a 39-point grid; ReLU with small B expected | grid best [16, 'relu'] 0.9537; GA [30, 'tanh'] 0.9487; BO [16, 'relu'] 0.9537; 2σ = 0.0086 |

![**Figure 4.** *Non-standard:* the ground-truth landscape (39-point grid, validation F1) with every configuration each search evaluated (▼ GA, ▲ BO) and their picks (★). BO concentrates on the small-B corner; the GA spreads its budget over the whole range.](../results/figures/landscape_footprint.png)

![**Figure 5.** Left/middle: regret vs number of evaluations, averaged over 60 (GA) and 20 (BO) seeds on the synthetic landscape. Right: share of the population held by copies of the initial best individual when only selection acts (40 seeds).](../results/figures/validation_curves.png)

**What the tests show.**

* **The objective behaves as theory predicts (O3).** With a fixed η and an epoch cap, a larger B means fewer SGD
  updates, so F1 falls with B for every activation (Spearman ρ = relu -1.00, sigmoid -0.99, tanh -0.99).
  Sigmoid, whose derivative is at most 0.25 and which saturates, is hurt most when updates are scarce: the
  ReLU–sigmoid gap grows from 0.056 at B = 16 to 0.578 at B = 1024. The optimum should therefore be at
  small B with ReLU/tanh, and that is where both searches ended. The shuffled-label null test (O2, F1 = 0.112)
  shows that the objective measures learning and not an artefact.
* **Both picks are as good as an exhaustive grid (O6)** to within 2σ of seed noise.
* **BO is clearly better than random search** at the same budget (B1: regret ≈ 10⁻⁶ vs ≈ 0.01, p < 10⁻⁴), finds
  B* within one grid step and the correct activation in 100 % of seeds, and follows the optimum when it moves.
* **The GA follows the optimum but does *not* beat random search** (G5, p = 0.21 and 0.56). We had predicted that it would.
  The search space has only ≈ 580 × 3 distinct configurations and the landscape is smooth and unimodal in log B,
  so 50 random samples already land close to the optimum. Mutation (p = 0.1 per bit, ~1 bit per child) and age-based
  removal of the best keep the GA exploring. The G7 null test shows that the GA does use the fitness signal
  (population quality +0.33 with the signal, -0.03 without). Its advantage is in population quality, not best-found.
* **Revised predictions.** G2 first required the windowed wheel ratio to exceed 100; the correct value for weights (0.001, 0.011, 0.021, 0.031) is 31, and the measured frequencies match the formula to 0.001.
  G6 first predicted that windowed takeover would be 2× raw takeover. It is 0.78 vs 0.40, because even
  without fitness a population of 10 with age replacement drifts towards one genotype (neutral drift 0.20). We added that drift baseline as a control.

# 6 With three more months

* **Multi-seed, noise-aware search.** Use the mean of ≥ 3 seeds (or a heteroscedastic GP) as fitness. Today σ ≈ 0.004
  is comparable to the gaps between the top configurations, so the "best" choice is partly luck.
* **Joint search with the learning rate.** B and η interact (the linear-scaling rule η ∝ B). We would test whether the
  preference for small B disappears when η is tuned per B, or with a fixed number of *updates* instead of epochs.
* **Repeat the whole pipeline over many seeds and splits** (e.g. 20 GA and 20 BO runs on the real objective) to
  get the distribution of picked configurations and test-F1, not one sample of each.
* **GA ablations:** elitism vs pure age-based selection, rank / tournament vs roulette, Gray coding vs binary (a
  1-bit change in binary can jump an octave), population size and lifespan sweeps; and also GA vs random search on
  higher-dimensional spaces (+ η, width, depth, weight decay), where we expect the GA to win.
* **BO ablations:** EI / PI vs UCB, κ schedules, kernel choice for the categorical dimension, and batch BO, plus a
  penalty for re-sampling the boundary.
* **Multi-fidelity methods** (Hyperband / BOHB) and compute-aware objectives (F1 per GPU-second).
* **Federated / per-client evaluation**: is the configuration that is best on pooled data also best for every
  client (writer)? Also check calibration and per-class F1 of the selected models.
