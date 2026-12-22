#!/usr/bin/env python3
"""Compare DeFoG vs DiPhon optimizer step budgets, numeric spread, and categorical hyperparams.
Output: plots/sanity_checks/config_overview.png"""
import math, os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

DEFOG_C, DIPHON_C = "#D95F02", "#7570B3"

def steps(n_train, bs, epochs):
    return math.ceil(n_train / bs) * epochs

# Panel A: (group, label, model, n_train, bs, epochs, lr)
RUNS = [
    ("DeFoG\n(paper)", "qm9_no_h", "DeFoG", 100_000, 1024, 1_000, 2e-4),
    ("DeFoG\n(paper)", "tree (50k)", "DeFoG", 128, 64, 50_000, 2e-4),
    ("DeFoG\n(paper)", "planar", "DeFoG", 128, 64, 100_000, 2e-4),
    ("DeFoG\n(paper)", "sbm", "DeFoG", 128, 32, 50_000, 2e-4),
    ("DeFoG\n(paper)", "zinc", "DeFoG", 220_000, 256, 300, 2e-4),
    ("DeFoG\n(paper)", "moses", "DeFoG", 1_584_663, 256, 300, 2e-4),
    ("DiPhon\n(paper)", "sbm (repo)", "DiPhon", 350, 64, 10_000, 2e-5),
    ("DiPhon\n(paper)", "d_regular", "DiPhon", 350, 48, 10_000, 2e-4),
    ("DiPhon\n(paper)", "pa", "DiPhon", 350, 64, 30_000, 2e-4),
    ("DiPhon\n(paper)", "metrofi", "DiPhon", 7_544, 128, 5_000, 2e-4),
    ("DiPhon\n(paper)", "sbm (ckpt)", "DiPhon", 350, 32, 40_000, 2e-4),
    ("DiPhon\n(paper)", "tree_graphon", "DiPhon", 350, 32, 60_000, 2e-4),
    ("Exp 1\n(ours, 500 ep)", "QM9", "DeFoG", 10_000, 256, 500, 2e-4),
    ("Exp 1\n(ours, 500 ep)", "QM9", "DiPhon", 10_000, 64, 500, 2e-5),
    ("Exp 1\n(ours, 500 ep)", "ZINC", "DeFoG", 10_000, 128, 500, 2e-4),
    ("Exp 1\n(ours, 500 ep)", "ZINC", "DiPhon", 10_000, 32, 500, 2e-5),
    ("Exp 1\n(ours, 500 ep)", "PROTEINS", "DeFoG", 10_000, 16, 500, 2e-4),
    ("Exp 1\n(ours, 500 ep)", "PROTEINS", "DiPhon", 10_000, 16, 500, 2e-5),
    ("Exp 1\n(ours, 500 ep)", "COLLAB", "DeFoG", 10_000, 8, 500, 2e-4),
    ("Exp 1\n(ours, 500 ep)", "COLLAB", "DiPhon", 10_000, 8, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "qm9_pure", "DeFoG", 1_681, 256, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "qm9_pure", "DiPhon", 1_681, 64, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "proteins_pure", "DeFoG", 188, 16, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "proteins_pure", "DiPhon", 188, 16, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "zinc_pure", "DeFoG", 8_000, 128, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "zinc_pure", "DiPhon", 8_000, 32, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "collab_n32_38", "DeFoG", 848, 32, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "collab_n32_38", "DiPhon", 848, 32, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "collab_n83_197", "DeFoG", 754, 4, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "collab_n83_197", "DiPhon", 754, 4, 500, 2e-5),
    ("Exp 2\n(ours, 500 ep)", "collab_pure", "DeFoG", 3_772, 4, 500, 2e-4),
    ("Exp 2\n(ours, 500 ep)", "collab_pure", "DiPhon", 3_772, 4, 500, 2e-5),
]

# Panel B: numeric log-scale spread (ZERO_POS marks exact 0 left of dotted break)
ZERO_POS = 1e-8
PARAMS = [
    ("lr (DeFoG)", "DeFoG", [("all 6 paper", 2e-4)], 2e-4),
    ("lr (DiPhon)", "DiPhon", [("5 paper + sbm ckpt", 2e-4), ("sbm repo", 2e-5)], 2e-5),
    ("DeFoG eta (inf)", "DeFoG", [("tree/sbm/qm9", 0), ("planar", 50), ("moses", 200), ("zinc/guac", 300)], 0),
    ("DeFoG omega (inf)", "DeFoG", [("tree/sbm/qm9", 0), ("planar", 0.05), ("zinc/guac", 0.1), ("moses", 0.5)], 0),
    ("DiPhon eps_time_train", "DiPhon", [("tree", 1e-7), ("d_reg", 1e-6), ("pa", 1e-5), ("sbm", 1e-3), ("metrofi", 1e-1)], 1e-3),
    ("DiPhon eps_sde_train", "DiPhon", [("tree", 1e-7), ("metrofi", 1e-5), ("sbm", 1e-4), ("d_reg", 1e-3), ("pa", 1e-1)], 1e-4),
    ("DiPhon eps_time (inf)", "DiPhon", [("tree", 1e-7), ("d_reg", 3e-7), ("sbm ckpt", 1e-4), ("pa", 5e-4), ("sbm repo", 1e-3), ("metrofi", 3e-2)], 1e-3),
    ("DiPhon eps_sde (inf)", "DiPhon", [("tree", 1e-7), ("sbm", 1e-5), ("pa", 1e-4), ("d_reg", 5e-3), ("metrofi", 5e-1)], 1e-5),
    ("DiPhon order (inf)", "DiPhon", [("sbm", 30), ("d_reg", 50), ("tree/pa/metrofi", 100)], 30),
]

# Panel C: categorical / discrete knobs across all author configs + Ours
DEFOG_COLS = ["qm9_no_h", "tree", "planar", "sbm", "zinc", "moses", "Ours ★"]
DEFOG_CAT = [
    ("transition",      ["marginal", "marginal", "marginal", "absorbfirst", "marginal", "marginal", "marginal"]),
    ("time_dist (tr)",  ["identity", "polydec",  "identity", "identity",    "polydec",  "polydec",  "polydec"]),
    ("time_dist (inf)", ["polydec",  "polydec",  "polydec",  "identity",    "polydec",  "polydec",  "polydec"]),
    ("n_layers",        ["9",        "10",       "10",       "8",           "12",       "12",       "10"]),
    ("rrwp_steps",      ["12",       "12",       "12",       "20",          "20",       "20",       "12"]),
    ("ema_decay",       ["0",        "0",        "0",        "0",           "0",        "0",        "0"]),
]
DIPHON_COLS = ["tree", "d_reg", "pa", "sbm (ckpt)", "sbm (repo)", "metrofi", "Ours ★"]
DIPHON_CAT = [
    ("predictor (inf)", ["em",    "milstein", "milstein", "heun",   "heun",   "milstein", "heun"]),
    ("time_sched (tr)", ["log",   "log",      "log",      "cosine", "cosine", "log",      "cosine"]),
    ("use_corrector",   ["False", "False",    "True",     "False",  "False",  "False",    "False"]),
    ("num_scales",      ["1000",  "500",      "1000",     "1000",   "1000",   "1000",     "1000"]),
    ("n_layers",        ["4",     "10",       "10",       "10",     "10",     "8",        "10"]),
    ("rrwp_steps",      ["10",    "20",       "20",       "20",     "20",     "20",       "20"]),
    ("ema_decay",       ["0.999", "0.999",    "0.999",    "0.999",  "0.999",  "0.999",    "0.999"]),
]
PALETTE = ["#E8F1FA", "#FCE8D5", "#E5F5E0", "#F3E5F5", "#FFF3CD"]

def draw_cat_grid(ax, cols, rows, title):
    for r, (name, vals) in enumerate(rows):
        uniq = list(dict.fromkeys(vals))
        cmap = {v: ("#F4F4F4" if len(uniq) == 1 else PALETTE[idx % len(PALETTE)]) for idx, v in enumerate(uniq)}
        for c, v in enumerate(vals):
            lw = 2.0 if c == len(cols) - 1 else 0.7
            ec = "#111" if c == len(cols) - 1 else "#AAA"
            ax.add_patch(patches.Rectangle((c, r), 1, 1, facecolor=cmap[v], edgecolor=ec, lw=lw))
            ax.text(c + 0.5, r + 0.5, v, ha="center", va="center", fontsize=8.5,
                    fontweight=("bold" if c == len(cols) - 1 else "normal"))
    ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(rows)); ax.invert_yaxis()
    ax.set_xticks(np.arange(len(cols)) + 0.5); ax.set_xticklabels(cols, fontsize=9, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)) + 0.5); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, fontsize=11, pad=26)

fig = plt.figure(figsize=(19, 13.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], width_ratios=[1.12, 1.0], hspace=0.28, wspace=0.24)
ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax3, ax4 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

# --- Panel A: Optimizer steps ---
groups = ["DeFoG\n(paper)", "DiPhon\n(paper)", "Exp 1\n(ours, 500 ep)", "Exp 2\n(ours, 500 ep)"]
y_map = {g: i for i, g in enumerate(groups)}
ax1.axvspan(8e4, 6.6e5, color=DIPHON_C, alpha=0.07)
ax1.axvspan(9.8e4, 2.6e5, color=DEFOG_C, alpha=0.08)
for g in groups:
    sub = [r for r in RUNS if r[0] == g]
    offsets = np.linspace(-0.36, 0.36, len(sub)) if len(sub) > 1 else [0.0]
    for (_, lbl, mod, n_tr, bs, ep, lr), dy in zip(sub, offsets):
        st = steps(n_tr, bs, ep)
        c = DEFOG_C if mod == "DeFoG" else DIPHON_C
        m = "o" if mod == "DeFoG" else "s"
        ax1.scatter(st, y_map[g] + dy, color=(c if lr >= 1e-4 else "white"), edgecolor=c, marker=m, s=68, lw=2, zorder=4)
        ax1.annotate(f"{lbl} (bs={bs})", (st, y_map[g] + dy), xytext=(5, 0), textcoords="offset points", fontsize=8, va="center", color="#222")
ax1.set_xscale("log"); ax1.set_xlim(2e3, 6e6)
ax1.set_yticks(range(len(groups))); ax1.set_yticklabels(groups, fontsize=11, fontweight="bold"); ax1.invert_yaxis()
ax1.set_xlabel("Total optimizer steps = ceil(n_train / batch_size) × epochs (log scale)")
ax1.set_title("A. Training Budget (filled = lr 2e-4, hollow = lr 2e-5)")
ax1.grid(axis="x", alpha=0.35, ls="--")
for y in np.arange(0.5, len(groups) - 0.5): ax1.axhline(y, color="grey", alpha=0.25, lw=1)
ax1.legend(handles=[
    plt.Line2D([], [], marker="o", color="w", markerfacecolor=DEFOG_C, markeredgecolor=DEFOG_C, ms=8, label="DeFoG (lr=2e-4)"),
    plt.Line2D([], [], marker="s", color="w", markerfacecolor=DIPHON_C, markeredgecolor=DIPHON_C, ms=8, label="DiPhon (lr=2e-4)"),
    plt.Line2D([], [], marker="s", color="w", markerfacecolor="white", markeredgecolor=DIPHON_C, mew=2, ms=8, label="DiPhon (lr=2e-5)"),
], loc="lower right", fontsize=9, frameon=True)

# --- Panel B: Cross-dataset numeric spread ---
ax2.axvline(ZERO_POS * 2.2, color="grey", ls=":", lw=1.2)
for i, (pname, mod, vals, ours) in enumerate(PARAMS):
    c = DEFOG_C if mod == "DeFoG" else DIPHON_C
    xs = [ZERO_POS if v == 0 else v for _, v in vals]
    pos_xs = [v for _, v in vals if v > 0]
    if len(pos_xs) > 1: ax2.plot([min(pos_xs), max(pos_xs)], [i, i], color=c, alpha=0.35, lw=4, zorder=2)
    for (ds, v), x in zip(vals, xs):
        ax2.scatter(x, i, color=c, s=55, alpha=0.85, zorder=3)
        ax2.annotate(ds, (x, i), xytext=(0, 7), textcoords="offset points", fontsize=7.2, ha="center", color="#333", rotation=18)
    ax2.scatter(ZERO_POS if ours == 0 else ours, i, marker="*", color="black", s=160, zorder=5, label="Our fixed config" if i == 0 else None)
ax2.set_xscale("log"); ax2.set_xlim(4e-9, 1e3)
ax2.set_xticks([ZERO_POS, 1e-7, 1e-5, 1e-3, 1e-1, 1e1, 1e2])
ax2.set_xticklabels(["0", "$10^{-7}$", "$10^{-5}$", "$10^{-3}$", "$10^{-1}$", "$10^{1}$", "$10^{2}$"])
ax2.set_yticks(range(len(PARAMS))); ax2.set_yticklabels([p[0] for p in PARAMS], fontsize=10); ax2.invert_yaxis()
ax2.axhline(1.5, color="grey", alpha=0.35, lw=1); ax2.axhline(3.5, color="grey", alpha=0.35, lw=1)
ax2.set_xlabel("Parameter value across author configs (log scale; left of dotted line = 0)")
ax2.set_title("B. Numeric Hyperparameter Spread (★ = our config)")
ax2.grid(axis="x", alpha=0.35, ls="--"); ax2.legend(loc="lower right", fontsize=9, frameon=True)

# --- Panel C: Categorical / discrete grids ---
draw_cat_grid(ax3, DEFOG_COLS, DEFOG_CAT, "C1. DeFoG Categorical / Discrete Hyperparameters (grey = constant)")
draw_cat_grid(ax4, DIPHON_COLS, DIPHON_CAT, "C2. DiPhon Categorical / Discrete Hyperparameters (grey = constant)")

fig.suptitle("DeFoG vs. DiPhon — Author Benchmarks vs. Our Exp 1 & Exp 2 Configs", fontsize=15, fontweight="bold", y=0.985)
out = "plots/sanity_checks/config_overview.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=220, bbox_inches="tight")
print(f"Saved {out}")
