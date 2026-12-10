#!/usr/bin/env python3
"""Fair real-data MMD floor (shared by Exp 1 and Exp 2):
MMD of k random *train* graphs vs the full test set (k=40 DeFoG, k=64 DiPhon), over several seeds.

Computes test-set and unique sampled train-graph statistics ONCE per dataset using DeFoG's exact
spectre_utils workers/bins/sigmas (compute_emd=False -> gaussian_tv), and evaluates MMD with
vectorized scipy cdist + cached ref-vs-ref term d_XX.

Examples (run from repo root in the defog env):
  python scripts/compute_floor.py --datasets QM9 ZINC PROTEINS
  python scripts/compute_floor.py --datasets COLLAB --out plots/exp1_cograph/val_metrics/floor_COLLAB.csv
  # Exp 2 = plain (non-cograph) datasets in data/<name>_pure/; --out only picks the CSV path
  # (default is the Exp 1 path), so Exp 2 floors do not mix into Exp 1 plots.
  python scripts/compute_floor.py --datasets qm9_pure zinc_pure proteins_pure collab_pure \
      --out plots/exp2_pure/val_metrics/floor.csv
"""
import argparse
import concurrent.futures
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

sys.path.insert(0, "external/DeFoG/src")
# [IMPORTED] DeFoG feature extractors
from analysis.spectre_utils import clustering_worker, degree_worker, orca, spectral_worker

# [OWN] Exp 1 sparse aliases (also serve dense dejoin_*); Exp 2 pure datasets use their folder name directly.
EXP1_DATASETS = {
    "QM9": "cograph_sparse",
    "ZINC": "cograph_zinc_sparse",
    "PROTEINS": "cograph_proteins_sparse",
    "COLLAB": "cograph_collab_sparse",
}
DEFAULT_OUT = "plots/exp1_cograph/val_metrics/floor.csv"


def orbit_worker(G):
    # [MIRRORED] inline code of spectre_utils.orbit_stats_all (per-graph mean orbit counts)
    return np.sum(orca(G), axis=0) / G.number_of_nodes()


# [MIRRORED] (worker, is_hist, sigma) as used in spectre_utils.py with compute_emd=False:
# degree_stats / spectral_stats sigma=1.0, clustering_stats bins=100 sigma=0.1, orbit sigma=30.0
METRICS = {
    "degree": (degree_worker, True, 1.0),
    "clustering": (lambda G: clustering_worker((G, 100)), True, 0.1),
    "orbit": (orbit_worker, False, 30.0),
    "spectre": (lambda G: spectral_worker(G, -1), True, 1.0),
}


def pad_and_norm(ref_vecs, pred_vecs, is_hist):
    # [MIRRORED] zero-pad to equal length (gaussian_tv) + pmf normalisation s/(sum+1e-6) (compute_mmd)
    max_len = max(max(len(v) for v in ref_vecs), max(len(v) for v in pred_vecs))

    def to_mat(vecs):
        M = np.zeros((len(vecs), max_len), dtype=np.float64)
        for i, v in enumerate(vecs):
            arr = np.asarray(v, dtype=np.float64)
            if is_hist:
                arr = arr / (arr.sum() + 1e-6)
            M[i, : len(arr)] = arr
        return M

    return to_mat(ref_vecs), to_mat(pred_vecs)


def disc_tv(A, B, sigma):
    # [MIRRORED, vectorised] dist_helper.disc + gaussian_tv: mean over ALL pairs of
    # exp(-TV^2 / (2 sigma^2)), TV = L1/2. Final MMD = |XX + YY - 2 XY| as in compute_mmd.
    d = cdist(A, B, metric="cityblock") * 0.5
    return float(np.exp(-(d * d) / (2.0 * sigma * sigma)).mean())


def load_split(folder, split):
    # [OWN]
    adjs = torch.load(f"data/{folder}/{split}.pt", weights_only=False)
    return [nx.from_numpy_array(a.numpy() if torch.is_tensor(a) else a) for a in adjs]


def compute_dataset_floor(name, ks, seeds, workers):
    # [OWN] caching: test-set features and the test-vs-test term (d_xx) are computed once;
    # only the small train-sample terms change per (k, seed).
    folder = EXP1_DATASETS.get(name, name)
    train = load_split(folder, "train")
    test = load_split(folder, "test")

    # Pre-draw all (k, seed) index sets so we only featurize unique sampled train graphs once.
    draws = {
        (k, seed): np.random.default_rng(seed).choice(len(train), k, replace=len(train) < k)
        for k in ks
        for seed in range(seeds)
    }
    uniq_idx = sorted({int(i) for idx in draws.values() for i in idx})
    pos_map = {orig: pos for pos, orig in enumerate(uniq_idx)}
    train_sub = [train[i] for i in uniq_idx]

    print(f"[{name}] featurizing {len(test)} test + {len(train_sub)} unique train graphs...", flush=True)
    mmd_by_draw = {key: {} for key in draws}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for m, (fn, is_hist, sigma) in METRICS.items():
            ref_vecs = list(ex.map(fn, test))
            trn_vecs = list(ex.map(fn, train_sub))
            X_ref, X_trn = pad_and_norm(ref_vecs, trn_vecs, is_hist)
            d_xx = disc_tv(X_ref, X_ref, sigma)
            for key, idx in draws.items():
                Y = X_trn[[pos_map[int(i)] for i in idx]]
                d_yy = disc_tv(Y, Y, sigma)
                d_xy = disc_tv(X_ref, Y, sigma)
                mmd_by_draw[key][m] = abs(d_xx + d_yy - 2.0 * d_xy)

    rows = []
    for k in ks:
        for seed in range(seeds):
            r = {"dataset": name, "k": k, "seed": seed, **mmd_by_draw[(k, seed)]}
            print(r, flush=True)
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(EXP1_DATASETS),
                   help="Exp 1 aliases (QM9 ZINC PROTEINS COLLAB) or any data/<name> folder (e.g. qm9_pure)")
    p.add_argument("--ks", type=int, nargs="+", default=[40, 64])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    rows = pd.read_csv(args.out).to_dict("records") if os.path.exists(args.out) else []
    for name in args.datasets:
        rows = [r for r in rows if r["dataset"] != name]
        rows.extend(compute_dataset_floor(name, args.ks, args.seeds, args.workers))
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
