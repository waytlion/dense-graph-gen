# Project Status: Handoff Notes (updated 2026-12-14)

Every session reads this first (see AGENTS.md → Multi-session coordination) and updates it before ending.

---

## 1. Goal (highest level)
- **Hypothesis 1 (current phase):** state-of-the-art graph generators (DeFoG, DiPhon) perform worse on **dense, low-rank-width** graphs (cograph **joins**) than on **sparse** graphs built from the same building blocks (cograph **unions**).
- **Hypothesis 2 (later):** a model that generates a decomposition tree first, then the graph (TD-GEN-style), does better.
- Open: is rank-width the right notion of "simple structure"? (confirm with PI)
- Exp 1 = cographs dense vs sparse (DeFoG + DiPhon, 4 base datasets × 2). Exp 2 = pure unpaired datasets (`collab_pure` N≤200, 5 disjoint COLLAB size bins `collab_n{32_38,39_46,47_57,58_82,83_197}_pure`, plus `qm9_pure`/`zinc_pure`/`proteins_pure` using Exp 1 node bounds, ≤10k graphs).

## 2. Next steps (in order)
1. **Commit latest local work** (`scripts/exp1_cograph/plot_val_metrics.py`, `analysis/dataset_summary.py`, `plots/exp1_cograph/val_metrics/floor.csv`, `plots/exp1_cograph/val_metrics/defog/`, `plots/analysis/`, `STATUS.md`) and push.
2. **Check Leipzig `sc-hpc` jobs (`29024306`–`29024473`)** once Uni Leipzig VPN / SSH is reachable (Exp 2 pure + 5 COLLAB bins + paper sanity checks + Exp 2 floors); only re-submit failed/timed-out runs on Capella if needed.
3. **Track Capella DiPhon Exp 1 resumes (`4657772`–`4657774`, running on `c38`):** once `proteins_dense`, `collab_sparse`, `collab_dense` finish (or hit 2-day timeout → resume), sync logs (`diphon_*.log` + `evalcurve_diphon_2398588_{0,1}.log`) and run `python scripts/exp1_cograph/plot_val_metrics.py --model diphon`.
4. **Optional / later:** Final 200-sample test eval for Exp 2 `collab_pure`, sanity-check PROTEINS dense `dejoin_orbit`, and switch `scripts/plot_generated_cographs.py` to real `dejoin_partition`.

## 3. Run states (Dresden verified 2026-12-14; Leipzig submitted 2026-12-11)
| Run | State | Next |
|---|---|---|
| DeFoG 8 cographs | ✅ trained (`defog_outputs/2026-10-26/`) | — |
| DeFoG dense dejoin re-eval | ✅ ALL 4 datasets 10/10 (`2397415` + `2398587_3`), synced + plotted (`MMD / floor`) | — |
| DiPhon QM9/ZINC dense+sparse, proteins_sparse | ✅ trained + QM9/ZINC dense dejoin re-eval 10/10 (`2398588_0/1` logs have full `dejoin_*`; `load_diphon()` patched) | rsync `evalcurve_diphon_2398588_*.log` + plot |
| DiPhon proteins_dense | 🏃 Capella `4657772` on `c38` (from **ep 299**) | ~1–2 rounds |
| DiPhon collab_sparse | 🏃 Capella `4657773` on `c38` (from **ep 349**) | ~1–2 rounds |
| DiPhon collab_dense | 🏃 Capella `4657774` on `c38` (from **ep 149**, `SKIP_REF=1`, 120G) | ~3–4 rounds |
| DeFoG / DiPhon collab_pure | ✅ 500 ep, val only (64 samples) | optional final test (§2.4) |
| Exp 1 50-seed floor (all 4 incl. COLLAB, `romeo`) | ✅ `9553631` done + synced → `plots/exp1_cograph/val_metrics/floor.csv` (`16/16` have `k=64 < k=40`; summary in `plots/analysis/`) | — |
| **Leipzig `sc-hpc` (`gpu-a30`, 2026-12-11)** | | |
| DeFoG `qm9_pure` / `zinc_pure` / `proteins_pure` | ⏳ submitted `29024306` / `29024307` / `29024308` | check logs + `timings.csv` |
| DiPhon `qm9_pure` / `zinc_pure` / `proteins_pure` | ⏳ submitted `29024309` / `29024310` / `29024311` | check logs + `timings.csv` |
| Paper sanity: DeFoG `tree` / DiPhon `sbm_2comms` | ⏳ submitted `29024358` / `29024359` | verify vs paper tables |
| Exp 2 COLLAB bins prep (`cpu-zen3`) | ⏳ submitted `29024422` | feeds 10 bin jobs |
| Exp 2 COLLAB bins DeFoG (`n32_38`..`n83_197`) | ⏳ `29024423, 29024425, 29024427, 29024429, 29024431` | chained `afterok:29024422` |
| Exp 2 COLLAB bins DiPhon (`n32_38`..`n83_197`) | ⏳ `29024424, 29024426, 29024428, 29024430, 29024432` | chained `afterok:29024422` |
| Exp 2 pure floors (`cpu-zen3`, 50 seeds) | ⏳ submitted `29024469` (`afterok:29024422`) | → `plots/exp2_pure/val_metrics/floor.csv` |
| Exp 1 cograph floors (`cpu-zen3`, 50 seeds) | ⏳ `29024470` (QM9), `29024471` (ZINC), `29024472` (PROTEINS), `29024473` (COLLAB) | → `plots/exp1_cograph/val_metrics/floor_*.csv` |
- DiPhon resumes: `sbatch --dependency=afterany:<job> scripts/run_diphon_cluster.sh <run>` (collab_dense: `SKIP_REF=1`, `--mem=120G`; export `WANDB__SERVICE_WAIT=300` before sbatch).

## 4. Key findings (2026-11-25; DeFoG, 40-sample val/eval, preliminary)
- **COLLAB:** join validity 0–27.5% (0% at ep 499) vs union validity ~100%. Strongest H1 signal.
- **QM9/ZINC/PROTEINS:** join validity ~98–100%, missing join edges ≈ 0, but parts much worse than sparse: parts degree MMD ~6–30× (PROTEINS 0.45 vs 0.014), orbit up to ~250× (ZINC). Clustering similar.
- **Orbit MMD broken on COLLAB** (dense, sparse, collab_pure): constant ≈ 1/n_gen + 1/n_ref (0.02589 = 1/40 + 1/1250) → kernel (σ=30) saturates on huge orbit counts. Don't report orbit for COLLAB.
- **Exp 2:** both models 30–90× above DiPhon's train-vs-test floor; DiPhon better on 4/5 metrics (val only).
- Val vs test (DeFoG, Exp 1): validity within ~2 pp; MMD on 40 samples 1–4× higher than on 1250 (small-sample bias), ranking holds.
- DiPhon (old metrics): union validity only 4.7–21.9% on QM9/ZINC vs 90–94% join validity.

## 5. Decisions
- **Dense graphs: only validity + `dejoin_*` metrics** (global MMDs dropped: dominated by join edges). Applied 12-09 in both repos (uncommitted, §7).
- Dejoin on **all** generated graphs (no validity filter). `validate_dejoin.py` passed.
- Ignore `*_ratio` keys. `SKIP_REF=1` for DiPhon *training* only (`gen` crashes on None refs at `main.py:573`).
- DeFoG samples with 1000 steps (yaml `sample_steps: 500` unused).

## 6. Reference: how things work
- **Data pipeline:** `data/<name>/{train,val,test}.pt` (on horse) is the source. DeFoG caches in `external/DeFoG/data/<name>/processed/` (symlink → `defog_data`), rebuilt via `source_fingerprint.txt`. DiPhon reads `data/<name>.pkl` (`scripts/export_cographs_for_diphon.py`; Exp 2 pure: `scripts/exp2_pure/prepare_pure_datasets.py`). Caches don't notice metric-code changes → delete DiPhon `ref_metrics` by hand.
- **Graph sizes:** cograph N = N_A + N_B. PROTEINS dense 61–93 (density 0.56), COLLAB dense 101–172 (density 0.69, ~5,800 edges). DiPhon pads to `max_node_num` (100 / 180).
- **Speed (measured):** DeFoG COLLAB dense 7.5 min/epoch train + ~38 min per validation (log prints epoch secs). DiPhon 16.5 min/epoch (PROTEINS dense), 20 min/epoch (COLLAB dense), excl. validation → ~3–5× slower; padding explains ≤1.3×, rest is DiPhon's step (not profiled). Total training work is comparable to the authors' Planar/SBM (DeFoG) and tree-graphon (DiPhon) runs.
- **Eval speed:** DeFoG `test_only` draws `final_model_chains_to_save` (20) chain gifs → ~2h per dense ckpt; eval script now sets 0. Metric compute is cheap (~10–20 min at 1250 refs, timed on login node); the observed 2.5h metric phase was likely CPU contention (4 jobs on one node), unverified.
- **Reference sets:** we compare against 1250 test graphs; authors use 32–100. Cap (e.g. 200) if eval gets too slow.
- **DeFoG eval:** per-ckpt `scripts/exp1_cograph/eval_defog_curve.sh` (one hydra dir per ckpt; `evaluate_all_checkpoints` overwrites `test_epoch0_*`). Recompute metrics without sampling: `general.generated_path=<generated_samples_rank0.pkl>` (exists for 2026-11-10 final tests).
- **DiPhon eval:** `main.py gen --model <run> --checkpoint <ckpt> --num-samples N --json-out ... --save-graphs-path ...` (`scripts/exp1_cograph/eval_diphon_curve.sh`).
- **GPU memory (same graph transformer, fp32):** ≈ L·B·n²·c·4 bytes + 2–4 GB (L=10, c≈2,300). n=200, B=4 → ~17–19 GB.
- **Cluster:** alpha login down → `ssh tibo990i@login2.romeo.hpc.tu-dresden.de` (no GPU, same filesystems, `squeue` for alpha hangs). Python on a login node needs `LD_LIBRARY_PATH=$WS/defog/lib:$LD_LIBRARY_PATH` and `LD_PRELOAD=/usr/lib64/libgomp.so.1` (graph-tool GOMP clash). Big jobs: `srun --account=p_scads_graphgen3d --partition=romeo --mem=64G ...`. Alpha RAM ≤120G per GPU.
- **Paths:** env `$WS/defog`; DeFoG outputs `$WS/defog_outputs/` (incl. `curve_eval/`); DiPhon ckpts/wandb `$WS/diphon_outputs/` (symlinked); logs `$WS/logs/`; `WS=/data/horse/ws/tibo990i-defog_env`.
- **Local plots:** `plots/exp1_cograph/val_metrics/<model>/` (`scripts/exp1_cograph/plot_val_metrics.py`; dense = re-eval `dejoin_*` vs sparse CSV), `plots/exp2_pure/val_metrics/` (`scripts/exp2_pure/plot_val_metrics.py`). Sync re-evals: `rsync -a --include='*/' --include='test_epoch0_res_0_general.txt' --exclude='*' alpha:$WS/defog_outputs/curve_eval/ external/DeFoG/outputs/curve_eval/`.

## 7. Uncommitted as of 12-09 (commit before next cluster job starts)
- `external/DeFoG/src/analysis/spectre_utils.py`, `external/diphon/src/metrics/val.py`: dense = validity + dejoin only; DeFoG ratio keys only for computed metrics.
- `scripts/exp1_cograph/eval_defog_curve.sh`: `general.final_model_chains_to_save=0`.
- Timing callback (`TimingCallback`, new trainings only): per-epoch `train_s`/`val_s`/cumulative → `timings.csv` + W&B `time/*`. DeFoG: `src/timing_callback.py`, csv in hydra run dir. DiPhon: `src/train/timing_callback.py`, csv in `checkpoints/<run>/`. Both `main.py` wire it in.
- `scripts/exp1_cograph/plot_val_metrics.py`, `scripts/exp2_pure/` (renamed from `exp2_pure_collab`, added `prepare_pure_datasets.py`), `plots/exp*`, DeFoG + DiPhon configs & `main.py` registration for `qm9_pure`/`zinc_pure`/`proteins_pure`, deleted `plots/comparison/*` + `scripts/plot_dense_vs_sparse.py` (moved by user), `.gitignore`, this file.

## 8. Housekeeping
- Optional: SSH push URL for main repo + `external/diphon` (`git remote set-url --push origin git@github.com:waytlion/<repo>.git`).
