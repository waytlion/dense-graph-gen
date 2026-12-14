#!/usr/bin/env python3
"""Dataset & floor summary tables + log-scale strip/median+IQR plots.

Usage (from repo root, defog env):
  python analysis/dataset_summary.py
  python analysis/dataset_summary.py --floor-glob "plots/exp1_cograph/val_metrics/floor*.csv" --datasets QM9 ZINC PROTEINS
"""
import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath("scripts"))
from compute_floor import EXP1_DATASETS

METRICS = ["degree", "clustering", "orbit", "spectre"]
K_COLORS = {40: "#D95F02", 64: "#7570B3"}


def summarize_floor(floor_glob: str, out_dir: str):
    paths = sorted(glob.glob(floor_glob))
    if not paths:
        print(f"No floor files matching {floor_glob}; skipping floor summary.")
        return
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset=["dataset", "k", "seed"], keep="last")

    rows = []
    for (ds, k), g in df.groupby(["dataset", "k"], sort=False):
        for m in METRICS:
            v = g[m].to_numpy(dtype=float)
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            rows.append(dict(
                dataset=ds, k=int(k), metric=m, n=len(v),
                median=med, q25=q25, q75=q75, mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0,
            ))
    summary = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "floor_summary.csv"), index=False)

    print("\n=== Floor Summary (median [Q25, Q75] | mean +- std) ===")
    for r in summary.to_dict("records"):
        print(f"  {r['dataset']:<10} k={r['k']:<2} {r['metric']:<10} (n={r['n']:2d}): "
              f"med={r['median']:.3e} [{r['q25']:.3e}, {r['q75']:.3e}] | mean={r['mean']:.3e} +- {r['std']:.3e}")

    datasets = list(dict.fromkeys(df["dataset"]))
    ks = sorted(df["k"].unique())
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.8 * len(METRICS), 4.6))
    for ax, m in zip(axes, METRICS):
        for ki, k in enumerate(ks):
            offset = (ki - (len(ks) - 1) / 2) * 0.28
            color = K_COLORS.get(k, f"C{ki}")
            for di, ds in enumerate(datasets):
                vals = df[(df["dataset"] == ds) & (df["k"] == k)][m].to_numpy(dtype=float)
                vals = np.maximum(vals, 1e-12)
                x = di + offset
                ax.scatter(x + rng.uniform(-0.08, 0.08, len(vals)), vals,
                           s=18, alpha=0.45, color=color, edgecolors="none",
                           label=f"k={k}" if di == 0 else None)
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                ax.errorbar(x, med, yerr=[[med - q25], [q75 - med]], fmt="D",
                            color="black", mfc=color, ms=6, lw=1.8, capsize=4, zorder=5)
        ax.set(title=f"{m} MMD floor", yscale="log", xticks=range(len(datasets)), xticklabels=datasets)
        ax.grid(axis="y", alpha=0.35, ls="--")
    axes[0].set_ylabel("Train vs. Test MMD (log scale)")
    axes[0].legend(title="Sample size", frameon=True)
    fig.suptitle("Real-Data MMD Floor Distribution Across Seeds (points + median & IQR)", fontweight="bold")
    plt.tight_layout()
    out_png = os.path.join(out_dir, "floor_distribution.png")
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved {out_png} and {os.path.join(out_dir, 'floor_summary.csv')}")


def summarize_datasets(datasets, out_dir: str, max_sample: int = 500):
    records = []
    rng = np.random.default_rng(42)
    for name in datasets:
        folder = EXP1_DATASETS.get(name, name)
        for split in ("train", "test"):
            path = f"data/{folder}/{split}.pt"
            if not os.path.exists(path):
                continue
            adjs = torch.load(path, weights_only=False)
            idx = rng.choice(len(adjs), min(len(adjs), max_sample), replace=False)
            for i in idx:
                a = adjs[int(i)]
                G = nx.from_numpy_array(a.numpy() if torch.is_tensor(a) else a)
                degs = [d for _, d in G.degree()]
                records.append(dict(
                    dataset=name, split=split, n_nodes=G.number_of_nodes(),
                    density=nx.density(G), clustering=nx.average_clustering(G),
                    mean_deg=float(np.mean(degs)) if degs else 0.0,
                ))
    if not records:
        return
    df = pd.DataFrame(records)
    print("\n=== Per-Graph Dataset Stats (median [Q25, Q75], up to 500 graphs/split) ===")
    for (ds, sp), g in df.groupby(["dataset", "split"], sort=False):
        fmt = lambda c: f"{np.median(g[c]):.3f} [{np.percentile(g[c],25):.3f}, {np.percentile(g[c],75):.3f}]"
        print(f"  {ds:<10} {sp:<5}: N={fmt('n_nodes')} | dens={fmt('density')} | clust={fmt('clustering')} | deg={fmt('mean_deg')}")

    props = [("n_nodes", "Node count N"), ("density", "Edge density"),
             ("clustering", "Avg clustering"), ("mean_deg", "Mean degree")]
    ds_list = list(dict.fromkeys(df["dataset"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {"train": "#1B9E77", "test": "#D95F02"}
    for ax, (col, title) in zip(axes.flat, props):
        for si, sp in enumerate(("train", "test")):
            offset = (si - 0.5) * 0.28
            for di, ds in enumerate(ds_list):
                vals = df[(df["dataset"] == ds) & (df["split"] == sp)][col].to_numpy(dtype=float)
                if not len(vals):
                    continue
                x = di + offset
                ax.scatter(x + rng.uniform(-0.08, 0.08, len(vals)), vals,
                           s=8, alpha=0.22, color=colors[sp], edgecolors="none",
                           label=sp if di == 0 else None)
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                ax.errorbar(x, med, yerr=[[med - q25], [q75 - med]], fmt="D",
                            color="black", mfc=colors[sp], ms=5, lw=1.6, capsize=3, zorder=5)
        ax.set(title=title, xticks=range(len(ds_list)), xticklabels=ds_list)
        ax.grid(axis="y", alpha=0.35, ls="--")
    axes[0, 0].legend(frameon=True)
    fig.suptitle("Per-Graph Dataset Properties: Train vs. Test (points + median & IQR)", fontweight="bold")
    plt.tight_layout()
    out_png = os.path.join(out_dir, "dataset_stats.png")
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--floor-glob", default="plots/exp1_cograph/val_metrics/floor*.csv")
    p.add_argument("--datasets", nargs="+", default=["QM9", "ZINC", "PROTEINS", "COLLAB"])
    p.add_argument("--out-dir", default="plots/analysis")
    args = p.parse_args()
    summarize_floor(args.floor_glob, args.out_dir)
    summarize_datasets(args.datasets, args.out_dir)


if __name__ == "__main__":
    main()
