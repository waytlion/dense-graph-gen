#!/usr/bin/env python3
"""Ablation 2: DiPhon on qm9_pure, lr {2e-5, 2e-4} x epoch {499, 2499} (no LR scheduler -> ep 499 ~ 500-epoch run).
Inputs:  logs/ablations/ablation_qm9_lr{2e-5,2e-4}_*.log, plots/exp2_pure/val_metrics/floor.csv (qm9_pure, k=64)
Outputs: plots/ablations/abl1_qm9_lr_steps/qm9_lr_steps.{csv,png}  (run from repo root)"""
import glob, os, sys
import matplotlib.pyplot as plt, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_diphon

OUT = "plots/ablations/abl1_qm9_lr_steps"
LRS, TARGETS, METRICS = ["2e-5", "2e-4"], [499, 2499], ["degree", "clustering", "orbit", "spectre"]
floor = pd.read_csv("plots/exp2_pure/val_metrics/floor.csv").groupby(["dataset", "k"]).mean().loc[("qm9_pure", 64)]
runs = {lr: load_diphon(sorted(glob.glob(f"logs/ablations/ablation_qm9_lr{lr}_*.log")))[0] for lr in LRS}

rows = []
for lr, df in runs.items():
    for t in TARGETS:
        r = df.iloc[(df["epoch"] - t).abs().argmin()]
        rows.append({"lr": lr, "epoch": int(r["epoch"]), **{f"{m}/floor": r[m] / floor[m] for m in METRICS if m in floor}})
table = pd.DataFrame(rows)
print(table.to_string(index=False, float_format="%.1f"))
os.makedirs(OUT, exist_ok=True)
table.to_csv(f"{OUT}/qm9_lr_steps.csv", index=False)

fig, axes = plt.subplots(1, len(METRICS), figsize=(4.4 * len(METRICS), 3.4))
for ax, m in zip(axes, METRICS):
    for (lr, df), c in zip(runs.items(), ["#7570B3", "#1B9E77"]):
        ax.plot(df["epoch"], df[m], "s--", color=c, ms=4, label=f"DiPhon lr={lr}")
    if m in floor: ax.axhline(floor[m], color="grey", ls=":", label="50-seed floor mean (k=64)")
    ax.set_yscale("log"); ax.grid(alpha=0.4); ax.set_title(f"{m} MMD"); ax.set_xlabel("epoch")
axes[0].set_ylabel("qm9_pure\nMMD"); axes[0].legend(fontsize=8)
fig.suptitle("Ablation 2: DiPhon on qm9_pure — lr × training length, val MMD (k=64)")
plt.tight_layout(); plt.savefig(f"{OUT}/qm9_lr_steps.png", dpi=200); plt.close()
print(f"saved {OUT}/qm9_lr_steps.{{csv,png}}")
