#!/usr/bin/env python3
"""Exp 2 (pure datasets & COLLAB size bins): DeFoG vs DiPhon validation curves.
Outputs: plots/exp2_pure/val_metrics/{defog_vs_diphon,collab_bins_defog_vs_diphon}.png"""
import ast, glob, re
import matplotlib.pyplot as plt, pandas as pd

BASE_DATASETS = [
    ("qm9_pure", "QM9 (N∈[6,9])"),
    ("zinc_pure", "ZINC (N∈[15,25])"),
    ("proteins_pure", "PROTEINS (N∈[30,50])"),
    ("collab_pure", "COLLAB (N≤200)"),
]
COLLAB_BINS = [
    ("collab_n32_38_pure", "COLLAB N∈[32,38]"),
    ("collab_n39_46_pure", "COLLAB N∈[39,46]"),
    ("collab_n47_57_pure", "COLLAB N∈[47,57]"),
    ("collab_n58_82_pure", "COLLAB N∈[58,82]"),
    ("collab_n83_197_pure", "COLLAB N∈[83,197]"),
]
LEGACY_DIPHON = {"collab_pure": ["logs/diphon/diphon_diphon_2392882.log", "logs/diphon/diphon_diphon_4591775.log"]}
METRICS = ["degree", "clustering", "orbit", "spectre", "wavelet"]
FLOOR_CSV = "plots/exp2_pure/val_metrics/floor.csv"

def load_diphon(paths):
    rows, ref = [], None
    for i, p in enumerate(paths):
        epoch = 0
        for line in open(p, errors="replace"):
            if m := re.findall(r"Epoch (\d+)", line): epoch = int(m[-1])
            if not line.startswith("Sampling statistics"): continue
            s = ast.literal_eval(line[len("Sampling statistics"):].strip())
            if "average_ratio" not in s: ref = s  # ref lines: val, then test -> keep last
            elif i == 0 or epoch > 0: rows.append({"epoch": epoch, **s})
    return pd.DataFrame(rows).drop_duplicates("epoch", keep="last"), ref

floor_df = pd.read_csv(FLOOR_CSV).groupby(["dataset", "k"])[METRICS[:-1]].mean() if glob.glob(FLOOR_CSV) else None

def plot_grid(datasets, title, out_path):
    fig, axes = plt.subplots(len(datasets), len(METRICS), figsize=(22, 3.4 * len(datasets)), sharex="row")
    print(f"\n=== {title} ===")
    print(f"{'Dataset':<21} {'Metric':<11} {'DeFoG':>10} {'DiPhon':>10} {'Flr40':>10} {'Flr64':>10} {'DF/Flr':>8} {'DP/Flr':>8}")
    for row_idx, (run, label) in enumerate(datasets):
        defog_csvs = sorted(glob.glob(f"external/DeFoG/outputs/*/*-{run}-{run}/val_metrics_history.csv"))
        defog = pd.read_csv(defog_csvs[-1]) if defog_csvs else None
        diphon_logs = LEGACY_DIPHON.get(run) or sorted(glob.glob(f"logs/diphon/diphon_{run}_*.log"))
        diphon, ref = load_diphon(diphon_logs) if diphon_logs else (None, None)

        for col_idx, m in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            if defog is not None and m in defog:
                ax.plot(defog["epoch"], defog[m], "o-", label="DeFoG (k=40)", color="#D95F02", ms=4)
            if diphon is not None and not diphon.empty and m in diphon:
                ax.plot(diphon["epoch"], diphon[m], "s--", label="DiPhon (k=64)", color="#7570B3", ms=4)

            f40 = floor_df.loc[(run, 40), m] if (floor_df is not None and (run, 40) in floor_df.index and m in floor_df) else None
            f64 = floor_df.loc[(run, 64), m] if (floor_df is not None and (run, 64) in floor_df.index and m in floor_df) else None
            if f40 is not None:
                ax.axhline(f40, color="#D95F02", ls=":", alpha=0.6, label="50-seed floor mean (k=40)")
                ax.axhline(f64, color="#7570B3", ls=":", alpha=0.6, label="50-seed floor mean (k=64)")
            if ref and m in ref:
                ax.axhline(ref[m], color="grey", ls=":", label="ref (full train vs test)")

            ax.set_yscale("log"); ax.grid(alpha=0.4)
            if row_idx == 0: ax.set_title(f"{m} MMD")
            if col_idx == 0: ax.set_ylabel(f"{label}\nMMD")
            if row_idx == len(datasets) - 1: ax.set_xlabel("epoch")

            dv = defog[m].iloc[-1] if (defog is not None and m in defog) else float("nan")
            pv = diphon[m].iloc[-1] if (diphon is not None and not diphon.empty and m in diphon) else float("nan")
            r40 = dv / f40 if f40 else float("nan")
            r64 = pv / f64 if f64 else float("nan")
            print(f"{run:<21} {m:<11} {dv:>10.5f} {pv:>10.5f} {f40 or float('nan'):>10.5f} {f64 or float('nan'):>10.5f} {r40:>7.1f}x {r64:>7.1f}x")

    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{title}\n(colored dotted: 50-seed mean floor at k=40/64; grey dotted: full train vs test ref)", y=0.995)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    print(f"saved {out_path}")

plot_grid(BASE_DATASETS, "Exp 2: Base Pure Datasets — DeFoG (k=40) vs DiPhon (k=64), val MMD",
          "plots/exp2_pure/val_metrics/defog_vs_diphon.png")
plot_grid(COLLAB_BINS, "Exp 2: COLLAB Size Bins — DeFoG (k=40) vs DiPhon (k=64), val MMD",
          "plots/exp2_pure/val_metrics/collab_bins_defog_vs_diphon.png")
