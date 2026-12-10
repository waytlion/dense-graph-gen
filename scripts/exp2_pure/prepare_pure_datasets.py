#!/usr/bin/env python3
"""Prepare pure (unpaired) base datasets for DeFoG (.pt) and DiPhon (.pkl).

- qm9 / zinc / proteins: reuses Exp 1 base-graph filtering from data_gen/data_gen.py
  (QM9 N in [6,9], ZINC [15,25], PROTEINS [30,50]), capped at --max-graphs (default 10,000),
  80/10/10 split (seed=42).
- collab: preserves the exact collab_pure pipeline (raw COLLAB, N <= 200, no connectivity
  or WL-dedup filter, random.shuffle seed=42, 80/10/10 split).
"""

import argparse
import pickle
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_networkx

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from data_gen.data_gen import DATASET_DEFAULTS, load_and_filter_base_graphs, split_base_graphs

DATA_DIR = REPO_ROOT / "data"

# 5 disjoint quantile bins of COLLAB (N <= 200, 4,715 graphs total; keeps all graphs).
COLLAB_BINS = [(32, 38), (39, 46), (47, 57), (58, 82), (83, 197)]


def save_splits(out_name: str, splits: dict):
    out_dir = DATA_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_graphs in splits.items():
        adjs = [torch.from_numpy(nx.to_numpy_array(g, dtype=np.float32)) for g in split_graphs]
        torch.save(adjs, out_dir / f"{split_name}.pt")

    out_pkl = DATA_DIR / f"{out_name}.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(splits, f, protocol=pickle.HIGHEST_PROTOCOL)
    counts = ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    print(f"Saved {out_dir}/*.pt and {out_pkl} ({counts})")


def _load_collab_raw_graphs(max_nodes: int = 200):
    raw_dataset = TUDataset(root=str(DATA_DIR / "collab"), name="COLLAB")
    graphs = []
    for data in raw_dataset:
        G = to_networkx(data, to_undirected=True)
        G_clean = nx.Graph()
        G_clean.add_nodes_from(range(G.number_of_nodes()))
        G_clean.add_edges_from(G.edges())
        if 0 < G_clean.number_of_nodes() <= max_nodes:
            graphs.append(G_clean)
    return graphs


def _split_and_save_raw(out_name: str, graphs: list, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    idx = list(range(len(graphs)))
    random.shuffle(idx)
    n_train, n_val = int(len(graphs) * 0.8), int(len(graphs) * 0.1)
    splits = {
        "train": [graphs[i] for i in idx[:n_train]],
        "val": [graphs[i] for i in idx[n_train : n_train + n_val]],
        "test": [graphs[i] for i in idx[n_train + n_val :]],
    }
    save_splits(out_name, splits)


def prepare_collab_raw(seed: int, max_nodes: int = 200, suffix: str = "pure"):
    """Exact legacy collab_pure loader (preserves trained collab_pure splits)."""
    graphs = _load_collab_raw_graphs(max_nodes=max_nodes)
    _split_and_save_raw(f"collab_{suffix}", graphs, seed=seed)


def prepare_collab_bins(seed: int, bins=COLLAB_BINS, suffix: str = "pure"):
    """Split raw COLLAB (N <= 200) into disjoint hard-bounded node-count bins."""
    graphs = _load_collab_raw_graphs(max_nodes=max(hi for _, hi in bins))
    for lo, hi in bins:
        subset = [g for g in graphs if lo <= g.number_of_nodes() <= hi]
        _split_and_save_raw(f"collab_n{lo}_{hi}_{suffix}", subset, seed=seed)


def prepare_pure(name: str, max_graphs: int, seed: int, min_nodes=None, max_nodes=None, suffix="pure"):
    if name == "collab" and min_nodes is None:
        return prepare_collab_raw(seed=seed, max_nodes=max_nodes or 200, suffix=suffix)

    use_default_bounds = min_nodes is None and max_nodes is None
    cache_path = str(DATA_DIR / f"{name}_base_unique.pt") if use_default_bounds else ""
    graphs = load_and_filter_base_graphs(
        dataset_name=name,
        root=str(DATA_DIR),
        cache_path=cache_path,
        min_nodes=min_nodes,
        max_nodes=max_nodes,
    )

    if max_graphs and len(graphs) > max_graphs:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(graphs), generator=g)[:max_graphs].tolist()
        graphs = [graphs[i] for i in idx]
        print(f"[{name}] capped to {len(graphs)} graphs (seed={seed})")

    train_g, val_g, test_g = split_base_graphs(graphs, seed=seed)
    save_splits(f"{name}_{suffix}", {"train": train_g, "val": val_g, "test": test_g})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=["qm9", "zinc", "proteins"], choices=list(DATASET_DEFAULTS))
    p.add_argument("--collab-bins", action="store_true", help="Also export the 5 disjoint COLLAB node-count bins")
    p.add_argument("--max-graphs", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-nodes", type=int, default=None, help="Override DATASET_DEFAULTS min_nodes")
    p.add_argument("--max-nodes", type=int, default=None, help="Override DATASET_DEFAULTS max_nodes")
    p.add_argument("--suffix", default="pure")
    args = p.parse_args()

    for name in args.datasets:
        prepare_pure(name, args.max_graphs, args.seed, args.min_nodes, args.max_nodes, args.suffix)
    if args.collab_bins:
        prepare_collab_bins(seed=args.seed, suffix=args.suffix)


if __name__ == "__main__":
    main()
