#!/usr/bin/env python3
"""Exp 2 (collab_pure): DeFoG vs DiPhon validation curves. Output: plots/exp2_pure_collab/val_metrics/defog_vs_diphon.png"""
import ast, glob, re
import matplotlib.pyplot as plt, pandas as pd

DEFOG_CSV = glob.glob("external/DeFoG/outputs/2026-11-16/*-collab_pure-collab_pure/val_metrics_history.csv")[0]
DIPHON_LOGS = ["logs/diphon/diphon_diphon_2392882.log", "logs/diphon/diphon_diphon_4591775.log"]  # train, resume
METRICS = ["degree", "clustering", "orbit", "spectre", "wavelet"]

def load_diphon(paths):
    rows, ref = [], None
    for i, p in enumerate(paths):
        epoch = 0
        for line in open(p, errors="replace"):
            if m := re.findall(r"Epoch (\d+)", line): epoch = int(m[-1])
            if not line.startswith("Sampling statistics"): continue
            s = ast.literal_eval(line[len("Sampling statistics"):].strip())
            if "degree_ratio" not in s: ref = s            # ref lines: val, then test -> keep last (test)
            elif i == 0 or epoch > 0: rows.append({"epoch": epoch, **s})  # skip resume sanity check
    return pd.DataFrame(rows).drop_duplicates("epoch", keep="last"), ref

defog = pd.read_csv(DEFOG_CSV)
diphon, ref = load_diphon(DIPHON_LOGS)

fig, axes = plt.subplots(1, len(METRICS), figsize=(22, 4.5))
for ax, m in zip(axes, METRICS):
    ax.plot(defog["epoch"], defog[m], "o-", label="DeFoG", color="#D95F02")
    ax.plot(diphon["epoch"], diphon[m], "s--", label="DiPhon", color="#7570B3")
    if ref: ax.axhline(ref[m], color="grey", ls=":", label="train vs test (floor)")
    ax.set(title=f"{m} MMD", xlabel="epoch", yscale="log"); ax.grid(alpha=.4)
axes[0].legend()
fig.suptitle("Exp 2: COLLAB (N≤200), DeFoG vs DiPhon, val MMD (64 samples)")
OUT = "plots/exp2_pure_collab/val_metrics/defog_vs_diphon.png"
plt.tight_layout(); plt.savefig(OUT, dpi=200)
print(f"saved {OUT}")
