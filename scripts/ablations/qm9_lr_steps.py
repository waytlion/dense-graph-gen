#!/usr/bin/env python3
"""Ablation 1: DiPhon on qm9_pure, lr {2e-5, 2e-4} x epoch {499, 2499} (no LR scheduler -> ep 499 ~ 500-epoch run).
Inputs:  --k 64 (default): logs/ablations/ablation_qm9_lr{2e-5,2e-4}_*.log, plots/exp2_pure/val_metrics/floor.csv
         --k 256: logs/ablations/k256/diphon_qm9_pure_lr*_2500ep/, plots/ablations/floor_k256.csv
Outputs: plots/ablations/abl1_qm9_lr_steps/qm9_lr_steps[_k256].{csv,png}  (run from repo root)"""
import argparse, glob, os, sys
import matplotlib.pyplot as plt, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_diphon, load_reeval

p = argparse.ArgumentParser(); p.add_argument("--k", type=int, default=64, choices=[64, 256]); K = p.parse_args().k
OUT, SFX = "plots/ablations/abl1_qm9_lr_steps", "" if K == 64 else f"_k{K}"
LRS, TARGETS, METRICS = ["2e-5", "2e-4"], [499, 2499], ["degree", "clustering", "orbit", "spectre"]
FLOOR = "plots/exp2_pure/val_metrics/floor.csv" if K == 64 else "plots/ablations/floor_k256.csv"
floor = pd.read_csv(FLOOR).groupby(["dataset", "k"]).mean(numeric_only=True).loc[("qm9_pure", K)]
if K == 64: runs = {lr: load_diphon(sorted(glob.glob(f"logs/ablations/ablation_qm9_lr{lr}_*.log")))[0] for lr in LRS}
else: runs = {lr: load_reeval(f"logs/ablations/k256/diphon_qm9_pure_lr{lr}_2500ep") for lr in LRS}

rows = []
for lr, df in runs.items():
    for t in TARGETS:
        r = df.iloc[(df["epoch"] - t).abs().argmin()]
        rows.append({"lr": lr, "epoch": int(r["epoch"]), **{f"{m}/floor": r[m] / floor[m] for m in METRICS if m in floor}})
table = pd.DataFrame(rows)
print(table.to_string(index=False, float_format="%.1f"))
os.makedirs(OUT, exist_ok=True)
table.to_csv(f"{OUT}/qm9_lr_steps{SFX}.csv", index=False)

fig, axes = plt.subplots(1, len(METRICS), figsize=(4.4 * len(METRICS), 3.4))
for ax, m in zip(axes, METRICS):
    for (lr, df), c in zip(runs.items(), ["#7570B3", "#1B9E77"]):
        ax.plot(df["epoch"], df[m], "s--", color=c, ms=4, label=f"DiPhon lr={lr}")
    if m in floor: ax.axhline(floor[m], color="grey", ls=":", label=f"50-seed floor mean (k={K})")
    ax.set_yscale("log"); ax.grid(alpha=0.4); ax.set_title(f"{m} MMD"); ax.set_xlabel("epoch")
axes[0].set_ylabel("qm9_pure\nMMD"); axes[0].legend(fontsize=8)
fig.suptitle(f"Ablation 1: DiPhon on qm9_pure — lr × training length, MMD (k={K})")
plt.tight_layout(); plt.savefig(f"{OUT}/qm9_lr_steps{SFX}.png", dpi=200); plt.close()
print(f"saved {OUT}/qm9_lr_steps{SFX}.{{csv,png}}")
