#!/usr/bin/env python3
"""Ablation 2: DeFoG vs DiPhon on 2 COLLAB bins, 1000 ep, val every 200 ep with k=100 samples.
Inputs:  external/DeFoG/outputs/2026-12-16/*_1000ep/val_metrics_history.csv,
         logs/ablations/ablation_diphon_collab_*_1000ep_*.log, plots/ablations/abl2_collab_bins_1000ep/floor_k100.csv
Outputs: plots/ablations/abl2_collab_bins_1000ep/collab_bins_1000ep.{csv,png}  (run from repo root; orbit skipped: broken on COLLAB)"""
import glob, os, sys
import matplotlib.pyplot as plt, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_diphon

OUT = "plots/ablations/abl2_collab_bins_1000ep"
BINS, METRICS = ["collab_n32_38_pure", "collab_n58_82_pure"], ["degree", "clustering", "spectre"]
COLORS = {"DeFoG": "#D95F02", "DiPhon": "#7570B3"}
floor = pd.read_csv(f"{OUT}/floor_k100.csv").groupby("dataset")[METRICS].mean()

rows, fig, axes = [], *plt.subplots(len(BINS), len(METRICS), figsize=(4.4 * len(METRICS), 3.4 * len(BINS)), sharex=True)
for i, b in enumerate(BINS):
    runs = {"DeFoG": pd.read_csv(glob.glob(f"external/DeFoG/outputs/2026-12-16/*-{b}-{b}_1000ep/val_metrics_history.csv")[0]),
            "DiPhon": load_diphon(sorted(glob.glob(f"logs/ablations/ablation_diphon_{b}_1000ep_*.log")))[0]}
    for model, df in runs.items():
        df = df[df["epoch"] > 0]
        rows += [{"bin": b, "model": model, "epoch": int(r["epoch"]), **{m: r[m] / floor.loc[b, m] for m in METRICS}} for _, r in df.iterrows()]
        for ax, m in zip(axes[i], METRICS):
            ax.plot(df["epoch"], df[m], "o-", color=COLORS[model], ms=4, label=model)
    for ax, m in zip(axes[i], METRICS):
        ax.axhline(floor.loc[b, m], color="grey", ls=":", label="50-seed floor mean (k=100)")
        ax.set_yscale("log"); ax.grid(alpha=0.4); ax.set_title(f"{b}: {m} MMD", fontsize=9)
    axes[i, 0].set_ylabel("MMD")
for ax in axes[-1]: ax.set_xlabel("epoch")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Ablation 2: COLLAB bins, 1000 ep — DeFoG vs DiPhon, val MMD (k=100)")
plt.tight_layout(); plt.savefig(f"{OUT}/collab_bins_1000ep.png", dpi=200); plt.close()

table = pd.DataFrame(rows).sort_values(["bin", "model", "epoch"])
table.to_csv(f"{OUT}/collab_bins_1000ep.csv", index=False)
print("MMD / floor (k=100):\n" + table.to_string(index=False, float_format="%.1f"))
print(f"saved {OUT}/collab_bins_1000ep.{{csv,png}}")

# summary: does longer training help? ep 599 vs ep 999, one column per metric x epoch
wide = table[table.epoch.isin([599, 999])].pivot(index=["bin", "model"], columns="epoch", values=METRICS)
wide.columns = [f"{m}_ep{e}" for m, e in wide.columns]
wide.round(1).to_csv(f"{OUT}/ep599_vs_ep999.csv")
print("\n" + wide.to_string(float_format="%.1f") + f"\nsaved {OUT}/ep599_vs_ep999.csv")
