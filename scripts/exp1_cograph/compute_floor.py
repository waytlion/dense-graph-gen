#!/usr/bin/env python3
"""Exp 1 fair floor: MMD of k random *train* graphs vs the test set (k = model sample count:
DeFoG 40, DiPhon 64), several seeds. Uses sparse (union) data; it also serves dense dejoin_*,
whose reference is the same sparse test set. Uses DeFoG's MMD functions (DiPhon's are a copy).
Output: plots/exp1_cograph/val_metrics/floor.csv (one row per dataset, k, seed).
Run from repo root in the defog env:  python scripts/exp1_cograph/compute_floor.py
"""
import argparse, os, sys
import networkx as nx, numpy as np, pandas as pd, torch

sys.path.insert(0, "external/DeFoG/src")
from analysis.spectre_utils import degree_stats, clustering_stats, orbit_stats_all, spectral_stats

DATASETS = {"QM9": "cograph_sparse", "ZINC": "cograph_zinc_sparse",
            "PROTEINS": "cograph_proteins_sparse", "COLLAB": "cograph_collab_sparse"}
METRICS = {"degree": degree_stats, "clustering": clustering_stats,
           "orbit": orbit_stats_all, "spectre": spectral_stats}
OUT = "plots/exp1_cograph/val_metrics/floor.csv"

p = argparse.ArgumentParser()
p.add_argument("--ks", type=int, nargs="+", default=[40, 64])
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--datasets", nargs="+", default=list(DATASETS))
args = p.parse_args()

load = lambda run, s: [nx.from_numpy_array(a.numpy()) for a in torch.load(f"data/{run}/{s}.pt")]
rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
for name in args.datasets:
    rows = [r for r in rows if r["dataset"] != name]  # recompute this dataset
    train, test = load(DATASETS[name], "train"), load(DATASETS[name], "test")
    for k in args.ks:
        for seed in range(args.seeds):
            idx = np.random.default_rng(seed).choice(len(train), k, replace=False)
            sample = [train[i] for i in idx]
            r = {"dataset": name, "k": k, "seed": seed,
                 **{m: f(test, sample, compute_emd=False) for m, f in METRICS.items()}}
            print(r, flush=True)
            rows.append(r)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"saved {OUT}")
