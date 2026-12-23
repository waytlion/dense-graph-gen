#!/usr/bin/env python3
"""Ablation 2: DeFoG vs DiPhon on 2 COLLAB bins, 1000 ep, val/ckpt every 200 ep.
Inputs:  --k 100 (default, training-time val): external/DeFoG/outputs/2026-12-16/*_1000ep/val_metrics_history.csv,
           logs/ablations/ablation_diphon_collab_*_1000ep_*.log, plots/ablations/abl2_collab_bins_1000ep/floor_k100.csv
         --k 256 (offline re-eval): logs/ablations/k256/{defog,diphon}_<bin>_1000ep/ + Exp 2 ep-499 ckpt
           logs/ablations/k256/{defog,diphon}_<bin>/ (500-ep run), plots/ablations/floor_k256.csv
Outputs: plots/ablations/abl2_collab_bins_1000ep/{collab_bins_1000ep,ep599_vs_ep999}[_k256].{csv,png}
(run from repo root; orbit skipped: broken on COLLAB)"""
import argparse, glob, os, sys
import matplotlib.pyplot as plt, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_diphon, load_reeval

p = argparse.ArgumentParser(); p.add_argument("--k", type=int, default=100, choices=[100, 256]); K = p.parse_args().k
OUT, SFX = "plots/ablations/abl2_collab_bins_1000ep", "" if K == 100 else f"_k{K}"
BINS, METRICS = ["collab_n32_38_pure", "collab_n58_82_pure"], ["degree", "clustering", "spectre"]
COLORS = {"DeFoG": "#D95F02", "DiPhon": "#7570B3"}
floor = pd.read_csv(f"{OUT}/floor_k100.csv" if K == 100 else "plots/ablations/floor_k256.csv")
floor = floor[floor.k == K].groupby("dataset")[METRICS].mean()

def load(model, b, suffix="_1000ep"):
    if K == 256: return load_reeval(f"logs/ablations/k256/{model.lower()}_{b}{suffix}")
    if model == "DeFoG": return pd.read_csv(glob.glob(f"external/DeFoG/outputs/2026-12-16/*-{b}-{b}_1000ep/val_metrics_history.csv")[0])
    return load_diphon(sorted(glob.glob(f"logs/ablations/ablation_diphon_{b}_1000ep_*.log")))[0]

rows, fig, axes = [], *plt.subplots(len(BINS), len(METRICS), figsize=(4.4 * len(METRICS), 3.4 * len(BINS)), sharex=True)
for i, b in enumerate(BINS):
    for model in COLORS:
        df = load(model, b); df = df[df["epoch"] > 0]
        base = load(model, b, "") if K == 256 else pd.DataFrame(columns=["epoch"])  # Exp 2 500-ep run, ep 499
        rows += [{"bin": b, "model": model, "run": run, "epoch": int(r["epoch"]), **{m: r[m] / floor.loc[b, m] for m in METRICS}}
                 for run, d in [("1000ep", df), ("exp2_500ep", base)] for _, r in d.iterrows()]
        for ax, m in zip(axes[i], METRICS):
            ax.plot(df["epoch"], df[m], "o-", color=COLORS[model], ms=4, label=model)
            if len(base): ax.plot(base["epoch"], base[m], "*", color=COLORS[model], ms=11, label=f"{model} Exp 2 (500-ep run)")
    for ax, m in zip(axes[i], METRICS):
        ax.axhline(floor.loc[b, m], color="grey", ls=":", label=f"50-seed floor mean (k={K})")
        ax.set_yscale("log"); ax.grid(alpha=0.4); ax.set_title(f"{b}: {m} MMD", fontsize=9)
    axes[i, 0].set_ylabel("MMD")
for ax in axes[-1]: ax.set_xlabel("epoch")
axes[0, 0].legend(fontsize=7)
fig.suptitle(f"Ablation 2: COLLAB bins, 1000 ep — DeFoG vs DiPhon, MMD (k={K})")
plt.tight_layout(); plt.savefig(f"{OUT}/collab_bins_1000ep{SFX}.png", dpi=200); plt.close()

table = pd.DataFrame(rows).sort_values(["bin", "model", "epoch"])
table.to_csv(f"{OUT}/collab_bins_1000ep{SFX}.csv", index=False)
print(f"MMD / floor (k={K}):\n" + table.to_string(index=False, float_format="%.1f"))

# summary: does longer training help? (k=256 adds ep 499 of the Exp 2 500-ep run)
wide = table[table.epoch.isin([499, 599, 999])].pivot(index=["bin", "model"], columns="epoch", values=METRICS)
wide.columns = [f"{m}_ep{e}" for m, e in wide.columns]
wide.round(1).to_csv(f"{OUT}/ep599_vs_ep999{SFX}.csv")
print("\n" + wide.to_string(float_format="%.1f") + f"\nsaved {OUT}/{{collab_bins_1000ep,ep599_vs_ep999}}{SFX}.*")
