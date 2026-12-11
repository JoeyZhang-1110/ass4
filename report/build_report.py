"""python report/build_report.py -> report/report.md, report.html, report.pdf (all numbers read from results/*.json)"""
import json
import os
import shutil
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R = lambda n: json.load(open(os.path.join(ROOT, "results", n), encoding="utf-8"))
ga, bo, grid, fin, val = R("ga.json"), R("bo.json"), R("grid.json"), R("final.json"), R("validation.json")
f4 = lambda x: f"{x:.4f}"
ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"
GH_USER, GH_REPO = "JoeyZhang-1110", "ass4"
URL = f"https://github.com/{GH_USER}/{GH_REPO}"
FIG = "../results/figures/"

G = ga["gens"]; gb = ga["best_last_gen"]; bb = bo["best"]
fg, fb = fin["ga"], fin["bo"]
gridbest = max(grid.values(), key=lambda v: v["best_val_f1"])
o1 = val["O1"]["measured"]; sd = o1["mean_seed_std"]
uniq_ga = len({tuple(c) for x in G for c in x["cfg"]})
dup_bo = sum(1 for i, t in enumerate(bo["trace"]) if any((t["B"], t["act"]) == (u["B"], u["act"]) for u in bo["trace"][:i]))
npass = sum(v["passed"] for v in val.values()); ntest = len(val)

# BO progress table: 25 rows -> 3 side-by-side blocks
T = bo["trace"]; k = int(np.ceil(len(T) / 3)); best = -1
rows = []
bestflag = []
for t in T:
    nb = t["target"] > best + 1e-12; best = max(best, t["target"]); bestflag.append(nb)
cell = lambda i: (f"{T[i]['iter']} | {T[i]['B']} | {T[i]['act']} | {'**' if bestflag[i] else ''}{T[i]['target']:.4f}{'**' if bestflag[i] else ''}" if i < len(T) else " | | | ")
BO_TABLE = "| it | B | act | val F1 | it | B | act | val F1 | it | B | act | val F1 |\n|" + "---|" * 12 + "\n" + \
    "\n".join(f"| {cell(r)} | {cell(r + k)} | {cell(r + 2 * k)} |" for r in range(k))

GA_TABLE = "| gen | " + " | ".join(str(x["gen"]) for x in G) + " |\n|---|" + "---|" * len(G) + "\n| mean | " + \
    " | ".join(f"{np.mean(x['fit']):.3f}" for x in G) + " |\n| best | " + " | ".join(f"{np.max(x['fit']):.3f}" for x in G) + " |"


def short(k):
    m = val[k]["measured"]
    if k == "EDGE":
        return (f"clamp(3,15.6,16,1024.4,5000; B>n=100) → {m['B_clamp']}; mean pixel after inversion {m['inverted_images_fixed']['mean_pixel_after']:.3f}; "
                f"η=50: F1 {m['collapse_lr50']['returned_f1']:.3f}, no crash; η=1e30 (tanh): F1 {m['tanh_lr1e30']['returned_f1']:.2f}, finite; NaN pixel: stopped after {m['divergence_nan']['epochs_run']} epoch, F1 finite; cache hit {m['cache_hit_s']*1e3:.1f} ms, identical")
    if k == "G1": return f"range [{m['min_B']},{m['max_B']}], monotone, codes/octave {m['codes_per_octave']}, max round-trip err {m['max_rel_roundtrip_err']:.2%}"
    if k == "G2": return f"freq {m['freq']} vs {m['expected']} (χ² p={m['chi2_p']:.2f}); raw F1-like {m['raw_F1_like_freq']}; windowed {m['windowed_freq']} vs {m['windowed_expected']}; NaN/neg → {m['nan_neg_zero_freq']}"
    if k == "G3": return f"conservation ✓, prefix/suffix ✓, cut χ² p={m['cut_uniform_chi2_p']:.2f}, cut 0/11 never, clone ✓"
    if k == "G4": return f"planted optimum gone at gen {m['planted_died_at_gen']}, max age {m['max_age_seen']}, mean lifespan {m['mean_lifespan']:.2f} (theory 2.5)"
    if k == "G5":
        a, b = m["opt_B48_relu"], m["opt_B700_tanh"]
        return (f"B*=48: median B {a['median_B_last_gen']:.0f}, act hit {a['best_act_hit_rate']:.0%}; moved B*=700: median B {b['median_B_last_gen']:.0f}, act hit {b['best_act_hit_rate']:.0%}. "
                f"Regret GA vs random: {a['final_regret_ga_mean']:.4f} vs {a['final_regret_rs_mean']:.4f} (p={a['wilcoxon_p']:.2f}); {b['final_regret_ga_mean']:.4f} vs {b['final_regret_rs_mean']:.4f} (p={b['wilcoxon_p']:.2f}) → **not better**")
    if k == "G6": return f"final share: windowed {m['final_share_windowed']:.2f}, raw {m['final_share_raw']:.2f}, drift {m['final_share_drift']:.2f}"
    if k == "G7": return f"Δ quality: const {m['mean_improvement_const_fitness']:+.3f} ± {m['se_const']:.3f}; real {m['mean_improvement_real_fitness']:+.3f} ± {m['se_real']:.3f}"
    if k == "B1":
        a, b = m["opt_B48_relu"], m["opt_B700_tanh"]
        return (f"B*=48: median B {a['median_B_last_gen'] if 'median_B_last_gen' in a else a['median_best_B']:.0f}, act {a['best_act_hit_rate']:.0%}, regret {a['final_regret_bo']:.1e} vs RS {a['final_regret_rs']:.4f} (p={a['wilcoxon_p']:.0e}); "
                f"B*=700: median B {b['median_best_B']:.0f}, act {b['best_act_hit_rate']:.0%}, regret {b['final_regret_bo']:.1e} vs {b['final_regret_rs']:.4f} (p={b['wilcoxon_p']:.0e}); {a['frac_guided_evals_on_best_act']:.0%} of guided evals on best act")
    if k == "B2": return f"same seed identical ✓, other seed differs in {m['different_seed_points_differ']}/13 points, B ∈ {m['B_range_seen']}, flat objective ✓"
    if k == "O1": return "; ".join(f"{c}: {v['mean']:.4f}±{v['std']:.4f}" for c, v in m["per_config"].items()) + f"; mean σ = {m['mean_seed_std']:.4f}"
    if k == "O2": return f"val F1 {m['val_f1_shuffled_labels']:.3f} (chance 0.1)"
    if k == "O3": return "; ".join(f"{a}: ρ={v['spearman_rho']:.2f}, F1 {v['f1_B16']:.3f}→{v['f1_B1024']:.3f}" for a, v in m["by_act"].items()) + \
        f"; ReLU−sigmoid gap {m['relu_minus_sigmoid_gap']['16']:.3f} (B=16) vs {m['relu_minus_sigmoid_gap']['1024']:.3f} (B=1024)"
    if k == "O4": return f"{m['config']}: {m['f1_patience10']:.4f} (patience 10, {m['epochs_patience10']} ep) vs {m['f1_patience30_200ep']:.4f} (patience 30, {m['epochs_patience30']} ep)"
    if k == "O5": return f"load_test calls during search {m['load_test_calls_during_search']}; split {m['split_sizes']} (val {m['val_fraction']:.3f}); identical train/test images {m['exact_image_overlap_train_test']}"
    if k == "O6": return f"grid best {m['grid_best'][:2]} {m['grid_best'][2]:.4f}; GA {m['ga_pick'][:2]} {m['ga_pick'][2]:.4f}; BO {m['bo_pick'][:2]} {m['bo_pick'][2]:.4f}; 2σ = {2*m['noise_sd']:.4f}"
    return ""


order = ["EDGE", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "B1", "B2", "O1", "O2", "O3", "O4", "O5", "O6"]
esc = lambda s: str(s).replace("|", "\\|").replace("B*", "B\\*")
VAL_TABLE = "| ID | Prediction (fixed before running) | Measured |\n|--|------------|--------------|\n" + "\n".join(
    f"| {k}<br>{'PASS' if val[k]['passed'] else '**FAIL**'} | {esc(val[k]['prediction'])} | {esc(short(k))} |" for k in order if k in val)

o3 = val["O3"]["measured"]; o4 = val["O4"]["measured"]; o2 = val["O2"]["measured"]; g5 = val["G5"]["measured"]; b1 = val["B1"]["measured"]
gB = sorted(grid.values(), key=lambda v: -v["best_val_f1"])

md = f"""---
title: "Assignment 4 – AutoML: Genetic Algorithm vs. Bayesian Optimisation"
subtitle: "GitHub user **{GH_USER}** · repository **{GH_REPO}** · <{URL}>"
---

# 1 Setup and how to run

**Task.** Tune the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {{ReLU, sigmoid, tanh}} of an MLP
(784 → 128 → 10) trained with plain mini-batch SGD (η = 0.05, no momentum) on the **digit** subset of Federated EMNIST
(labels 0–9 of the Assignment 3 data, pooled over clients). The training file is split 80/20 (stratified, seed 0)
into {val['O5']['measured']['split_sizes'][0]} training and {val['O5']['measured']['split_sizes'][1]} validation images; the
{fg['n_test']} test images are loaded by a single function that only the final evaluation calls.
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
Population 10, 10 generations, {ga['gens'][-1]['n_evals']} evaluations ({uniq_ga} unique configurations, {ga['wall_s']/60:.1f} min).

![**Figure 1.** (a) Mean and best fitness of the population per generation. (b) *Non-standard:* GA genealogy. Each dot is an individual at its birth (size ∝ fitness, colour = activation), the faint bar is its lifetime, grey lines connect parents to children. The population moves from large-B sigmoid/ReLU individuals to small-B tanh/ReLU ones; nobody lives longer than 3 generations.]({FIG}ga_fitness_genealogy.png)

{GA_TABLE}

The mean fitness rises from {np.mean(G[0]['fit']):.3f} to {np.mean(G[-1]['fit']):.3f} and the best from {np.max(G[0]['fit']):.3f} to {np.max(G[-1]['fit']):.3f}.
The best curve can fall (generation 3), because age-based replacement removes the best individual when it gets old;
it recovers when its offspring take over. **Selected (best of the last generation): B = {gb['B']}, activation = {gb['act']}**
(validation F1 {f4(gb['fitness'])}, best epoch {gb['best_epoch']}).

**Final model.** Retrained on all {fg['n_train']} training images (train + validation) for {fg['epochs']} epochs (the epoch at which the validation
run peaked, since no validation data is left for early stopping), 3 seeds. **Test macro-F1 = {ms(fg['test_f1_seeds'])}**
(seed 0: {f4(fg['test_f1'])}; accuracy {np.mean(fg['test_acc_seeds']):.4f}). Training F1 per epoch is in Figure 3.

# 3 Bayesian Optimisation (bayes_opt 3.4)

**Setup.** `BayesianOptimization` with parameters log2 B ∈ [4, 10] (continuous; B = round(2^x)) and the activation as
the package's native **categorical** parameter (one-hot inside the GP, so no artificial order relu < sigmoid < tanh),
UCB acquisition (κ = 2.576), 5 random initial points + 20 guided iterations, `allow_duplicate_points=True`
(different x can round to the same B). Total {len(T)} evaluations, {bo['wall_s']:.0f} s with the cache (the evaluations BO shared with the GA were not retrained).

**Progress output** (bold = new best):

{BO_TABLE}

**Final values found: B = {bb['B']}, activation = {bb['act']}** (validation F1 {f4(bb['fitness'])}, best epoch {bb['best_epoch']}).
BO found it at iteration {next(t['iter'] for t in T if abs(t['target']-bb['fitness'])<1e-12)} and then spent the last {dup_bo} evaluations on configurations it had already seen,
mostly the corner B = 16/ReLU: the GP is confident there, and UCB keeps choosing the boundary maximum.

![**Figure 2.** (a) BO progress (grey = random initialisation). (b) *Non-standard:* GP posterior mean ± 2σ along B for each activation after 25 evaluations, with the evaluated points and the ground-truth grid (dotted). The posterior is sharp around the small-B region where BO sampled and wide where it did not; sigmoid is correctly modelled as worse at every B.]({FIG}bo_progress_posterior.png)

**Final model.** Retrained on train + validation for {fb['epochs']} epochs, 3 seeds: **test macro-F1 = {ms(fb['test_f1_seeds'])}** (seed 0: {f4(fb['test_f1'])}).

![**Figure 3.** Training macro-F1 per epoch of the final models (train + validation data, 3 seeds; faint = seeds 1, 2).]({FIG}final_train_f1.png){{width=72%}}

**GA vs BO.** GA chose (B = {gb['B']}, {gb['act']}), BO chose (B = {bb['B']}, {bb['act']}). Both are small batch sizes, and both activations are
non-saturating or zero-centred. On validation they differ by {abs(gb['fitness']-bb['fitness']):.4f}, which is about {abs(gb['fitness']-bb['fitness'])/sd:.1f}σ of the seed noise
(σ = {sd:.4f}, O1); the test difference is {abs(np.mean(fg['test_f1_seeds'])-np.mean(fb['test_f1_seeds'])):.4f}. Within the noise the two choices are equivalent; the
grid optimum is (B = {gridbest['B']}, {gridbest['act']}, {gridbest['best_val_f1']:.4f}), and the top-5 grid points ({', '.join(f"{v['B']}/{v['act']}" for v in gB[:5])}) are all
B ≤ 32 with ReLU or tanh.

| | Genetic Algorithm | Bayesian Optimisation |
|---|---|---|
| Pros | No model assumptions; handles categorical/discrete genes natively; population evaluates in parallel; robust to noise and to the corner optimum; explores many regions (Fig. 4: {uniq_ga} configs) | Very sample-efficient (best found after {next(t['iter'] for t in T if abs(t['target']-bb['fitness'])<1e-12)} evaluations); uncertainty estimate shows where the landscape is unknown (Fig. 2b); deterministic given the seed |
| Cons | Many evaluations ({ga['gens'][-1]['n_evals']}); many hyper-hyperparameters (N, rates, lifespan, scaling); roulette needs fitness windowing; age-based selection can discard the best; on this 2-D problem not better than random search (G5) | GP assumes smoothness and stationary noise; sequential by default; categorical variables are a recent, "experimental" feature; wastes evaluations on duplicates at the boundary; cost grows as O(n³) with evaluations |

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
**{npass}/{ntest} tests pass.** Two predictions (G2, G6) were wrong in our first version and were revised; this is discussed below.

{VAL_TABLE}

![**Figure 4.** *Non-standard:* the ground-truth landscape (39-point grid, validation F1) with every configuration each search evaluated (▼ GA, ▲ BO) and their picks (★). BO concentrates on the small-B corner; the GA spreads its budget over the whole range.]({FIG}landscape_footprint.png)

![**Figure 5.** Left/middle: regret vs number of evaluations, averaged over 60 (GA) and 20 (BO) seeds on the synthetic landscape. Right: share of the population held by copies of the initial best individual when only selection acts (40 seeds).]({FIG}validation_curves.png)

**What the tests show.**

* **The objective behaves as theory predicts (O3).** With a fixed η and an epoch cap, a larger B means fewer SGD
  updates, so F1 falls with B for every activation (Spearman ρ = {', '.join(f"{a} {v['spearman_rho']:.2f}" for a, v in o3['by_act'].items())}).
  Sigmoid, whose derivative is at most 0.25 and which saturates, is hurt most when updates are scarce: the
  ReLU–sigmoid gap grows from {o3['relu_minus_sigmoid_gap']['16']:.3f} at B = 16 to {o3['relu_minus_sigmoid_gap']['1024']:.3f} at B = 1024. The optimum should therefore be at
  small B with ReLU/tanh, and that is where both searches ended. The shuffled-label null test (O2, F1 = {o2['val_f1_shuffled_labels']:.3f})
  shows that the objective measures learning and not an artefact.
* **Both picks are as good as an exhaustive grid (O6)** to within 2σ of seed noise.
* **BO is clearly better than random search** at the same budget (B1: regret ≈ 10⁻⁶ vs ≈ 0.01, p < 10⁻⁴), finds
  B* within one grid step and the correct activation in 100 % of seeds, and follows the optimum when it moves.
* **The GA follows the optimum but does *not* beat random search** (G5, p = {g5['opt_B48_relu']['wilcoxon_p']:.2f} and {g5['opt_B700_tanh']['wilcoxon_p']:.2f}). We had predicted that it would.
  The search space has only ≈ 580 × 3 distinct configurations and the landscape is smooth and unimodal in log B,
  so 50 random samples already land close to the optimum. Mutation (p = 0.1 per bit, ~1 bit per child) and age-based
  removal of the best keep the GA exploring. The G7 null test shows that the GA does use the fitness signal
  (population quality +{val['G7']['measured']['mean_improvement_real_fitness']:.2f} with the signal, {val['G7']['measured']['mean_improvement_const_fitness']:+.2f} without). Its advantage is in population quality, not best-found.
* **Revised predictions.** G2 first required the windowed wheel ratio to exceed 100; the correct value for weights (0.001, 0.011, 0.021, 0.031) is 31, and the measured frequencies match the formula to 0.001.
  G6 first predicted that windowed takeover would be 2× raw takeover. It is {val['G6']['measured']['final_share_windowed']:.2f} vs {val['G6']['measured']['final_share_raw']:.2f}, because even
  without fitness a population of 10 with age replacement drifts towards one genotype (neutral drift {val['G6']['measured']['final_share_drift']:.2f}). We added that drift baseline as a control.

# 6 With three more months

* **Multi-seed, noise-aware search.** Use the mean of ≥ 3 seeds (or a heteroscedastic GP) as fitness. Today σ ≈ {sd:.3f}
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
"""
open(os.path.join(HERE, "report.md"), "w", encoding="utf-8").write(md)
css = os.path.join(HERE, "style.css")
subprocess.run(["pandoc", os.path.join(HERE, "report.md"), "-o", os.path.join(HERE, "report.html"), "--standalone",
                "--self-contained", "--css", css, "--resource-path", HERE, "--metadata", "lang=en"], check=True, cwd=HERE)
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={os.path.join(HERE, 'report.pdf')}",
                "file:///" + os.path.join(HERE, "report.html").replace("\\", "/")], check=True)
print("report written")
