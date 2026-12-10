# Project Status: Handoff Notes (updated 2026-12-09)

Every session reads this first (see AGENTS.md → Multi-session coordination) and updates it before ending.

---

## 1. Goal (highest level)
- **Hypothesis 1 (current phase):** state-of-the-art graph generators (DeFoG, DiPhon) perform worse on **dense, low-rank-width** graphs (cograph **joins**) than on **sparse** graphs built from the same building blocks (cograph **unions**).
- **Hypothesis 2 (later):** a model that generates a decomposition tree first, then the graph (TD-GEN-style), does better.
- Open: is rank-width the right notion of "simple structure"? (confirm with PI)
- Exp 1 = cographs dense vs sparse (DeFoG + DiPhon, 4 base datasets × 2). Exp 2 = pure unpaired datasets (`collab_pure` N≤200, 5 disjoint COLLAB size bins `collab_n{32_38,39_46,47_57,58_82,83_197}_pure`, plus `qm9_pure`/`zinc_pure`/`proteins_pure` using Exp 1 node bounds, ≤10k graphs).

## 2. Next steps (in order)
1. **Commit pending work** (uncommitted since 11-25, see §7), push, `git pull && git submodule update` on cluster **before** pending jobs start.
2. **Check cluster jobs** (unverified since 11-25; alpha + romeo logins timed out on 12-09): DiPhon proteins_dense / collab_sparse / collab_dense resumes (2398589–91, likely need more 2-day rounds); evals 2398587 (DeFoG collab_dense), 2398588 (DiPhon QM9/ZINC dense).
3. **Fair real-data floor:** per dataset, MMD of 40 (DeFoG) / 64 (DiPhon) random *train* graphs vs test set → report ratio = model MMD / floor. Sparse floor also serves dense `dejoin_*`. Needed to compare across datasets (raw MMDs are not comparable). **Script ready, not run:** `scripts/compute_floor.py` (cached stats + vectorized `gaussian_tv`, 5 seeds, supports Exp 1 & Exp 2 + `--out`) → `plots/exp1_cograph/val_metrics/floor*.csv`; `plot_val_metrics.py` reads `floor*.csv` and draws floor band + summary bars as MMD/floor. COLLAB sparse data only on cluster.
4. Sync DiPhon dejoin evals + finished trainings → DiPhon parts plot (extend `scripts/exp1_cograph/plot_val_metrics.py --model diphon`, loader for `curve_eval/<run>/epoch<N>.json`).
5. Final tests with more samples (Exp 2: DeFoG `test_only` ~200 samples; DiPhon `gen --num-samples`).
6. Sanity-check PROTEINS dense `dejoin_orbit` ≈ 1.0 (look at de-joined generated graphs: parts too dense?).
7. `scripts/plot_generated_cographs.py`: use real `dejoin_partition` (own `partition_graph` differs on near-joins).

## 3. Run states (last verified 2026-11-25)
| Run | State | Next |
|---|---|---|
| DeFoG 8 cographs | ✅ trained (`defog_outputs/2026-10-26/`) | — |
| DeFoG dense dejoin re-eval | ✅ QM9/ZINC/PROTEINS 10/10 (job 2397415); COLLAB 1/10 → **2398587** | check |
| DiPhon QM9/ZINC dense+sparse, proteins_sparse | ✅ trained | dense: dejoin re-eval **2398588** |
| DiPhon proteins_dense | 🏃 2397387 ep 130 @11-25 → resume 2398589 | ~3 more rounds |
| DiPhon collab_sparse | 🏃 2397388 ep 302 @11-25 → resume 2398590 | ~1–2 more |
| DiPhon collab_dense | 🏃 2397417 (120G, `SKIP_REF=1`) ep 95 @11-25 → resume 2398591 | ~3 more |
| DeFoG / DiPhon collab_pure | ✅ 500 ep, val only (64 samples) | final test (§2.5) |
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
