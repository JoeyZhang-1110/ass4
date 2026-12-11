"""python -m experiments.plots  -> results/figures/*.png (reads results/*.json only)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from automl.core import ROOT

RES = os.path.join(ROOT, "results"); FIG = os.path.join(RES, "figures"); os.makedirs(FIG, exist_ok=True)
L = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
COL = {"relu": "#1f77b4", "tanh": "#2ca02c", "sigmoid": "#d62728"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)


ga, bo, grid, fin, val = L("ga.json"), L("bo.json"), L("grid.json"), L("final.json"), L("validation.json")

# 1. GA fitness vs generation  +  2. genealogy (non-standard)
if ga:
    G = ga["gens"]; g = [x["gen"] for x in G]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.5]})
    ax[0].plot(g, [np.mean(x["fit"]) for x in G], "o-", label="population mean")
    ax[0].plot(g, [np.max(x["fit"]) for x in G], "s-", label="population best")
    ax[0].plot(g, np.maximum.accumulate([np.max(x["fit"]) for x in G]), "k:", label="best ever (all generations)")
    ax[0].set(xlabel="generation", ylabel="fitness = validation macro-F1", title="(a) GA fitness per generation")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    a = ax[1]; pos = {}
    for x in G:
        for i, (B, act), f, born, par in zip(x["id"], x["cfg"], x["fit"], x["born"], x["parents"]):
            if i not in pos:
                pos[i] = (born, B, act, f, par)
    for i, (born, B, act, f, par) in pos.items():
        for p in par:
            if p >= 0 and p in pos:
                a.plot([pos[p][0], born], [pos[p][1], B], color="grey", lw=.5, alpha=.5, zorder=1)
    # lifespan bars
    life = {}
    for x in G:
        for i in x["id"]:
            life.setdefault(i, [x["gen"], x["gen"]])[1] = x["gen"]
    for i, (born, B, act, f, par) in pos.items():
        a.plot([life[i][0], life[i][1]], [B, B], color=COL[act], lw=2.5, alpha=.35, zorder=2, solid_capstyle="round")
        a.scatter(born, B, s=15 + 400 * max(f - 0.8, 0) ** 1.5 * 10, color=COL[act], edgecolor="k", lw=.4, zorder=3)
    a.set_yscale("log", base=2); a.set_yticks([16, 32, 64, 128, 256, 512, 1024]); a.set_yticklabels([16, 32, 64, 128, 256, 512, 1024])
    for k, c in COL.items():
        a.scatter([], [], color=c, label=k)
    a.legend(fontsize=8, loc="upper right", ncol=3)
    a.set(xlabel="generation (dot = birth, bar = lifetime, grey = parent→child)", ylabel="batch size B",
          title="(b) GA genealogy: size ∝ fitness")
    save(fig, "ga_fitness_genealogy.png")

# 3. landscape heatmap with search footprints (non-standard)
if grid and ga and bo:
    Bs = sorted({v["B"] for v in grid.values()}); acts = ["relu", "tanh", "sigmoid"]
    M = np.array([[grid[f"{a},{B}"]["best_val_f1"] for B in Bs] for a in acts])
    fig, ax = plt.subplots(figsize=(10, 3.0))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.85, vmax=M.max(), extent=[-0.5, len(Bs) - .5, 2.5, -0.5])
    for r in range(3):
        for c in range(len(Bs)):
            ax.text(c, r, f"{M[r, c]:.3f}", ha="center", va="center", fontsize=7, color="w" if M[r, c] < 0.93 else "k")
    xi = lambda B: np.interp(np.log2(B), np.log2(Bs), np.arange(len(Bs)))
    seen = {(B, a) for x in ga["gens"] for B, a in x["cfg"]}
    ax.scatter([xi(B) for B, a in seen], [acts.index(a) - .28 for B, a in seen], marker="v", s=22, color="orange", edgecolor="k", lw=.4, label=f"GA evaluated ({len(seen)} unique)")
    ax.scatter([xi(t["B"]) for t in bo["trace"]], [acts.index(t["act"]) + .28 for t in bo["trace"]], marker="^", s=22, color="magenta", edgecolor="k", lw=.4, label=f"BO evaluated ({len(bo['trace'])})")
    b1, b2 = ga["best_last_gen"], bo["best"]
    ax.scatter(xi(b1["B"]), acts.index(b1["act"]) - .28, marker="*", s=220, color="orange", edgecolor="k", label="GA pick")
    ax.scatter(xi(b2["B"]), acts.index(b2["act"]) + .28, marker="*", s=220, color="magenta", edgecolor="k", label="BO pick")
    ax.set_xticks(range(len(Bs))); ax.set_xticklabels(Bs); ax.set_yticks(range(3)); ax.set_yticklabels(acts)
    ax.set_xlabel("batch size B (log-spaced grid)"); ax.set_title("Ground-truth landscape (39-point grid, val macro-F1) with where each search spent its budget")
    plt.colorbar(im, ax=ax, pad=.01, label="val F1 (clipped at 0.85)")
    ax.legend(fontsize=7, loc="lower left", ncol=4, framealpha=.9)
    save(fig, "landscape_footprint.png")

# 4. BO progress + posterior slices (non-standard)
if bo:
    T = bo["trace"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    it = [t["iter"] for t in T]
    ax[0].scatter(it, [t["target"] for t in T], c=[COL[t["act"]] for t in T], s=25, zorder=3)
    ax[0].plot(it, np.maximum.accumulate([t["target"] for t in T]), "k-", label="best so far")
    ax[0].axvspan(.5, 5.5, color="grey", alpha=.15, label="random init")
    for k, c in COL.items():
        ax[0].scatter([], [], color=c, label=k)
    ax[0].set(xlabel="BO iteration", ylabel="val macro-F1", title="(a) BO progress", ylim=(max(0.6, min(t['target'] for t in T) - .02), None))
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    P = bo.get("posterior", {})
    for a, p in P.items():
        x = np.array(p["x"]); mu = np.array(p["mu"]); sd = np.array(p["sd"])
        ax[1].plot(2 ** x, mu, color=COL[a], label=f"{a} GP mean ±2σ"); ax[1].fill_between(2 ** x, mu - 2 * sd, mu + 2 * sd, color=COL[a], alpha=.12)
        pts = [t for t in T if t["act"] == a]
        ax[1].scatter([t["B"] for t in pts], [t["target"] for t in pts], color=COL[a], edgecolor="k", s=18, zorder=3)
    if grid:
        for a in COL:
            pts = sorted((v["B"], v["best_val_f1"]) for v in grid.values() if v["act"] == a)
            ax[1].plot(*zip(*pts), ls=":", color=COL[a], lw=1)
    ax[1].set_xscale("log", base=2); ax[1].set_ylim(0.8, 0.97)
    ax[1].set(xlabel="batch size B", ylabel="val macro-F1", title="(b) GP posterior per activation (dotted = grid truth)")
    ax[1].legend(fontsize=7, loc="lower left")
    save(fig, "bo_progress_posterior.png")

# 5. final training curves
if fin:
    fig, ax = plt.subplots(figsize=(7, 3.0))
    for name, ls in (("ga", "-"), ("bo", "--")):
        r = fin[name]
        for s, tf in enumerate(r["train_f1_seeds"]):
            ax.plot(range(1, len(tf) + 1), tf, ls, color="orange" if name == "ga" else "magenta", alpha=1 if s == 0 else .35,
                    label=f"{name.upper()} pick B={r['B']}, {r['act']} (test F1 {np.mean(r['test_f1_seeds']):.4f})" if s == 0 else None)
    ax.set(xlabel="epoch", ylabel="training macro-F1 (train+val, 9 517 imgs)", title="Final training on 100 % of the training file (3 seeds)")
    ax.set_ylim(0.8, 1.0); ax.grid(alpha=.3); ax.legend(fontsize=8)
    save(fig, "final_train_f1.png")

# 6. validation figures
if val:
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
    for k, tag, title in (("G5", "opt_B48_relu", "GA vs random (B*=48, ReLU)"), ("B1", "opt_B700_tanh", "BO vs random (optimum moved: B*=700, tanh)")):
        if k in val:
            m = val[k]["measured"][tag]; a = ax[0] if k == "G5" else ax[1]
            cg = m["curve_ga"] if k == "G5" else m["curve_bo"]
            a.plot(range(1, len(cg) + 1), cg, label=k[0].replace("G", "GA").replace("B", "BO") + " (mean regret)")
            a.plot(range(1, len(m["curve_rs"]) + 1), m["curve_rs"], label="random search")
            a.set_yscale("log"); a.set(xlabel="evaluations", ylabel="regret = f* − best found", title=title); a.legend(fontsize=8); a.grid(alpha=.3)
    if "G6" in val:
        s = val["G6"]["measured"]["share_of_initial_best_by_gen"]
        for k, v in s.items():
            ax[2].plot(v, "o-", ms=3, label=k)
        ax[2].set(xlabel="generation", ylabel="share of population", title="Takeover of initial best (no variation)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    save(fig, "validation_curves.png")
print("figures written to", FIG)
