#!/usr/bin/env python3
"""
Generate side-by-side comparison plots for Dense vs Sparse cograph experiments.

--model defog  : reads val_metrics_history.csv from external/DeFoG/outputs/2026-10-26/
--model diphon : parses 'Sampling statistics {...}' lines from DiPhon SLURM logs in --log-dir
Figures are written to out_dir
"""

import argparse
import ast
import glob
import os
import re

import matplotlib.pyplot as plt
import pandas as pd

# Dataset display name -> (dense run name, sparse run name)
DATASETS = {
    "QM9": ("cograph_dense", "cograph_sparse"),
    "ZINC": ("cograph_zinc_dense", "cograph_zinc_sparse"),
    "PROTEINS": ("cograph_proteins_dense", "cograph_proteins_sparse"),
    "COLLAB": ("cograph_collab_dense", "cograph_collab_sparse"),
}
DEFOG_PATTERN = "external/DeFoG/outputs/2026-10-26/*-{run}-{run}/val_metrics_history.csv"
# dense runs: per-checkpoint re-eval with dejoin metrics (scripts/exp1_cograph/eval_defog_curve.sh)
DEFOG_EVAL = "external/DeFoG/outputs/curve_eval/{run}/epoch*/test_epoch0_res_0_general.txt"
FLOOR_GLOB = "plots/exp1_cograph/val_metrics/floor*.csv"  # scripts/compute_floor.py
FLOOR_K = {"DeFoG": 40, "DiPhon": 64}  # floor sample count = model's val/eval sample count
MMDS = [("degree", "Degree"), ("clustering", "Clustering Coefficient"), ("orbit", "Orbit (Graphlet)"), ("spectre", "Spectral Eigenvalue")]

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
})

DENSE_COLOR = "#D95F02"   # Red-Orange
SPARSE_COLOR = "#1B9E77"  # Teal-Green


def load_defog(run: str):
    """Dense: re-eval txt files (one per checkpoint, 'key: (value, 0.0)'); sparse: training CSV."""
    rows = []
    for f in glob.glob(DEFOG_EVAL.format(run=run)):
        r = {k: float(v.strip(" ()\n").split(",")[0]) for k, v in (l.split(":", 1) for l in open(f) if ":" in l)}
        rows.append({"epoch": int(re.search(r"epoch(\d+)/", f).group(1)), **r})
    if rows:
        return pd.DataFrame(rows).sort_values("epoch", ignore_index=True)
    matches = sorted(glob.glob(DEFOG_PATTERN.format(run=run)))
    return pd.read_csv(matches[-1]) if matches else None


def load_diphon(run: str, log_dir: str):
    """Parse DiPhon metrics for `run`: prefers evalcurve_diphon_*.log (dejoin re-evals),
    falling back to the newest diphon_*.log training log."""
    eval_rows = {}
    for path in sorted(glob.glob(os.path.join(log_dir, "evalcurve_diphon_*.log"))):
        cur_ep = None
        with open(path, errors="replace") as f:
            for line in f:
                if m := re.match(r"===\s+(\S+)\s+epoch\s+(\d+)", line):
                    cur_ep = int(m.group(2)) if m.group(1) == run else None
                elif cur_ep is not None and line.startswith("Sampling statistics"):
                    # Ref stats (if computed) precede gen stats, so last entry per epoch is gen
                    eval_rows[cur_ep] = ast.literal_eval(line[len("Sampling statistics"):].strip())
    if eval_rows:
        return pd.DataFrame([{"epoch": ep, **s} for ep, s in sorted(eval_rows.items())])

    logs = []
    for path in glob.glob(os.path.join(log_dir, "diphon_*.log")):
        with open(path, errors="replace") as f:
            m = re.match(r"Job (\d+) running (\S+)", f.readline())
        if m and m.group(2) == run:
            logs.append((int(m.group(1)), path))
    if not logs:
        return None

    rows, epoch = [], 0
    with open(max(logs)[1], errors="replace") as f:
        for line in f:
            epochs = re.findall(r"Epoch (\d+)", line)
            if epochs:
                epoch = int(epochs[-1])
            if line.startswith("Sampling statistics"):
                stats = ast.literal_eval(line[len("Sampling statistics"):].strip())
                rows.append({"epoch": epoch, **stats})
    return pd.DataFrame(rows) if rows else None


def plot_pair(ax, df_dense, df_sparse, dense_col, sparse_col, scale=1.0, log=False):
    """Plot dense `dense_col` vs sparse `sparse_col`; skip a side if the column is missing."""
    for df, c, label, color, marker, ls in (
        (df_dense, dense_col, f"Dense (Join): {dense_col}", DENSE_COLOR, "o", "-"),
        (df_sparse, sparse_col, f"Sparse (Union): {sparse_col}", SPARSE_COLOR, "s", "--"),
    ):
        if c in df.columns:
            ax.plot(df["epoch"], df[c] * scale, label=label, color=color,
                    marker=marker, linestyle=ls, linewidth=2.2)
    if log:
        ax.set_yscale("log")
    ax.legend(frameon=True)


def load_floor(model):
    """{dataset: DataFrame(mean, std) indexed by metric} for this model's sample count, or {}."""
    paths = sorted(glob.glob(FLOOR_GLOB))
    if not paths:
        return {}
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset=["dataset", "k", "seed"], keep="last")
    df = df[df["k"] == FLOOR_K[model]].drop(columns=["k", "seed"])
    return {d: g.drop(columns="dataset").agg(["mean", "std"]).T for d, g in df.groupby("dataset")}


def plot_dataset_curves(name, df_dense, df_sparse, model, out_dir, floor=None):
    """Plot 6-panel comparison for a single dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"{model} — {name}: Dense (Join) vs. Sparse (Union) Training Curves",
                 fontweight="bold", y=0.98)

    # Validity: join_acc for dense, union_acc for sparse
    ax = axes[0, 0]
    if "cograph_join_acc" in df_dense.columns:
        ax.plot(df_dense["epoch"], df_dense["cograph_join_acc"] * 100, label="Dense (Join Validity)",
                color=DENSE_COLOR, marker="o", linewidth=2.2)
    if "cograph_union_acc" in df_sparse.columns:
        ax.plot(df_sparse["epoch"], df_sparse["cograph_union_acc"] * 100, label="Sparse (Union Validity)",
                color=SPARSE_COLOR, marker="s", linestyle="--", linewidth=2.2)
    ax.set(ylabel="Validity (%)", title="Cograph Topological Validity", ylim=(-5, 105))
    ax.legend(frameon=True)

    # share of join edges missing between the two de-joined parts (dense only)
    ax = axes[0, 1]
    plot_pair(ax, df_dense, df_sparse, "dejoin_missing_frac", None, scale=100)
    ax.set(ylabel="Missing join edges (%)", title="Dense: Missing Join Edges (lower is better)")

    # parts: dense de-joined graphs vs sparse unions (same reference graphs)
    for ax, (col, title) in zip([axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]], MMDS):
        plot_pair(ax, df_dense, df_sparse, f"dejoin_{col}", col, log=True)
        ax.set(ylabel="MMD (log scale)", title=f"Parts: {title} MMD (lower is better)")
        if floor is not None and col in floor.index:
            mu, sd = floor.loc[col, "mean"], floor.loc[col, "std"]
            ax.axhline(mu, color="grey", ls=":", label=f"train vs test, k={FLOOR_K[model]} (floor)")
            ax.axhspan(max(mu - sd, 1e-12), mu + sd, color="grey", alpha=0.15)
            ax.legend(frameon=True)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_file = os.path.join(out_dir, f"{name.lower()}_dense_vs_sparse.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")


def plot_cross_dataset_summary(summary_records, model, out_dir, ratio=False):
    """Plot cross-dataset comparison bar charts at latest epoch (MMD / floor if ratio)."""
    if not summary_records:
        return
    df = pd.DataFrame(summary_records)

    unit = f"MMD / floor (k={FLOOR_K[model]})" if ratio else "MMD"
    metrics_to_plot = [
        ("validity", "Join / Union Validity (%)", False),
        ("orbit", f"Parts: Orbit {unit} (log scale)", True),
        ("degree", f"Parts: Degree {unit} (log scale)", True),
        ("clustering", f"Parts: Clustering {unit} (log scale)", True),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{model} — Cross-Dataset Performance Gap: Dense vs. Sparse", fontweight="bold", y=0.98)

    datasets = df["dataset"].unique()
    x = range(len(datasets))
    width = 0.35

    for idx, (m_col, m_title, is_log) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        get = lambda d, mode: df[(df["dataset"] == d) & (df["mode"] == mode)][m_col].values[0]
        ax.bar([i - width / 2 for i in x], [get(d, "Dense") for d in datasets], width,
               label="Dense (Join)", color=DENSE_COLOR)
        ax.bar([i + width / 2 for i in x], [get(d, "Sparse") for d in datasets], width,
               label="Sparse (Union)", color=SPARSE_COLOR)
        if is_log:
            ax.set_yscale("log")
            if ratio:
                ax.axhline(1.0, color="grey", ls=":", label="floor")
        else:
            ax.set_ylim(0, 105)
        ax.set_xticks(list(x))
        ax.set_xticklabels(datasets)
        ax.set_title(m_title)
        ax.legend(frameon=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_file = os.path.join(out_dir, "all_datasets_dense_vs_sparse_summary.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")


def summary_row(name, mode, df):
    """Last epoch; dense MMDs are the de-joined (parts) values."""
    last = df.iloc[-1]
    pre = "dejoin_" if mode == "Dense" else ""
    valid = last.get("cograph_join_acc" if mode == "Dense" else "cograph_union_acc", float("nan"))
    return {
        "dataset": name,
        "mode": mode,
        "epoch": last["epoch"],
        "validity": valid * 100,
        **{k: last.get(pre + k, float("nan")) for k in ("degree", "clustering", "orbit", "spectre")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["defog", "diphon"], default="defog")
    parser.add_argument("--log-dir", default="logs/diphon", help="Local copy of DiPhon SLURM logs")
    args = parser.parse_args()

    out_dir = os.path.join("plots/exp1_cograph/val_metrics", args.model)
    os.makedirs(out_dir, exist_ok=True)
    load = load_defog if args.model == "defog" else (lambda run: load_diphon(run, args.log_dir))
    model = "DeFoG" if args.model == "defog" else "DiPhon"

    floors = load_floor(model)
    summary_records = []
    for name, (dense_run, sparse_run) in DATASETS.items():
        floor = floors.get(name)
        df_dense, df_sparse = load(dense_run), load(sparse_run)
        if df_dense is None or df_sparse is None:
            print(f"Skipping {name}: missing results.")
            continue

        print(f"Plotting curves for {name} (Dense: {len(df_dense)} pts, Sparse: {len(df_sparse)} pts)...")
        plot_dataset_curves(name, df_dense, df_sparse, model, out_dir, floor)
        summary_records += [summary_row(name, "Dense", df_dense), summary_row(name, "Sparse", df_sparse)]

    # bars as MMD / floor only if every plotted dataset has a floor (else units would mix)
    ratio = bool(summary_records) and all(r["dataset"] in floors for r in summary_records)
    if ratio:
        for r in summary_records:
            for k in ("degree", "clustering", "orbit", "spectre"):
                r[k] /= floors[r["dataset"]].loc[k, "mean"]
    plot_cross_dataset_summary(summary_records, model, out_dir, ratio)


if __name__ == "__main__":
    main()
