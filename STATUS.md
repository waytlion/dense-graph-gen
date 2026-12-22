# Project Status: Handoff Notes (updated 2026-12-16)

Every session reads this first (see AGENTS.md → Multi-session coordination) and updates it before ending.

---

## 1. Goal (highest level)
- **Hypothesis 1 (current phase):** state-of-the-art graph generators (DeFoG, DiPhon) perform worse on **dense, low-rank-width** graphs (cograph **joins**) than on **sparse** graphs built from the same building blocks (cograph **unions**).
- **Hypothesis 2 (later):** a model that generates a decomposition tree first, then the graph (TD-GEN-style), does better.
- Open: is rank-width the right notion of "simple structure"? (confirm with PI)
- Exp 1 = cographs dense vs sparse (DeFoG + DiPhon, 4 base datasets × 2). Exp 2 = pure unpaired datasets (`collab_pure` N≤200, 5 disjoint COLLAB size bins `collab_n{32_38,39_46,47_57,58_82,83_197}_pure`, plus `qm9_pure`/`zinc_pure`/`proteins_pure` using Exp 1 node bounds, ≤10k graphs).

## 2. Next steps (in order)
1. **Sync completed `floor_collab_pure` (`29123599`) + Exp 2 bin 5 (`29036015`, ep 398/500 ~01:30 AM):** rsync `plots/exp2_pure/val_metrics/floor.csv` and the 5 DiPhon COLLAB bin logs (`diphon_collab_n*_pure_290360*.log`) from `sc-hpc`, then run `python scripts/exp2_pure/plot_val_metrics.py` (writes both `defog_vs_diphon.png` and `collab_bins_defog_vs_diphon.png` with 50-seed `k=40/64` floors + grey full train-vs-test ref).
2. **Collect overnight ablations on `sc-hpc`:**
   - **Ablation 2 (`qm9_lr_steps`):** `29124840` (`lr=2e-4`, 2500 ep), `29124841` (`lr=2e-5`, 2500 ep) — compare all 4 cells `{2e-5, 2e-4} × {ep 499, ep 2499}` (`13.5k` vs `67.5k` steps).
   - **Ablation 3 (`collab_bins_1000ep`):** `29124786`/`87` (DeFoG), `29124842`/`43` (DiPhon), `29124790` (`floor_k100`) on `collab_n32_38_pure` & `collab_n58_82_pure` (1000 ep, `k=100`, val every 200 ep).
3. **Profile DiPhon speed (`analysis/profile_diphon.py`):** push/pull to `sc-hpc` and run on a GPU node (`--model qm9_pure` and `--model collab_n58_82_pure`, with/without `--tf32` / `--compile-perturb`) to measure exact ms/% per sub-phase before optimizing anything.
4. **Track Capella Exp 1 DiPhon resumes (`4659231`–`4659233`, `PD Priority`) & sync Dresden dejoin logs:** `rsync -avz 'alpha:/data/horse/ws/tibo990i-defog_env/logs/evalcurve_diphon_2398588_*.log' logs/diphon/` (requires TU Dresden VPN / live `ssh alpha`), then `python scripts/exp1_cograph/plot_val_metrics.py --model diphon`.
5. **Commit latest local work** (stage by name — never `git commit -a`; check both submodules; note `external/diphon/configs/config_sbm_2comms.py` has user `#!` comments) and push.

## 3. Run states (verified 2026-12-16 18:15)
| Run | State | Next |
|---|---|---|
| **TU Dresden (`alpha` / `capella` / `romeo`)** | | |
| DeFoG 8 cographs + 4 dense dejoin re-evals | ✅ ALL DONE (`2397415` + `2398587_3`), synced + plotted (`MMD / floor`) | — |
| Exp 1 50-seed floor (all 4 incl. COLLAB, `romeo`) | ✅ `9553631` done + synced → `plots/exp1_cograph/val_metrics/floor.csv` | — |
| DiPhon QM9/ZINC dense+sparse, proteins_sparse | ✅ trained + QM9/ZINC dense dejoin re-eval 10/10 (`2398588_0/1`) | rsync `evalcurve_diphon_2398588_*.log` via `alpha` |
| DiPhon `proteins_dense` / `collab_sparse` / `collab_dense` | ⏳ Capella `4659231` / `4659232` / `4659233` (`PD Priority`, `--exclude=c38`) | wait for Capella queue |
| **Leipzig `sc-hpc` (`gpu-a30` / `gpu-l40s` / `cpu-zen3`)** | | |
| Exp 2 DeFoG all 8 (`qm9`/`zinc`/`proteins` + 5 COLLAB bins) | ✅ ALL 8 DONE (`29036000..14`), synced to `external/DeFoG/outputs/2026-12-15/` | — |
| Exp 2 DiPhon base 3 (`qm9`/`zinc`/`proteins`) | ✅ ALL 3 DONE (`29036001/03/05`), synced to `logs/diphon/` | — |
| Exp 2 DiPhon COLLAB bins 1–4 (`n32_38`..`n58_82`) | ✅ 4/5 DONE (`29036007/09/11/13`) | rsync after bin 5 |
| Exp 2 DiPhon COLLAB bin 5 (`n83_197`) | 🏃 `29036015` (ep 398/500 at 16:51, `32h26m` at 18:15, ETA ~01:30 AM) | rsync + plot Exp 2 bins |
| Exp 2 50-seed floors (`floor_exp2` + `floor_collab_pure`) | ✅ `29036018` synced; ✅ `29123599` (`floor_collab_pure`) DONE on `sc-hpc` | rsync `floor.csv` + re-plot |
| Paper sanity: DeFoG `tree` (50k ep) | ✅ `29037645` DONE (`19h33m`, peak **92.5% V.U.N.** ep 19,999) → `plots/sanity_checks/defog_tree.csv` | — |
| Ablation 1 (`sbm2_sampler_grid`): `ours_ep1999` + official `checkpoint-sbm.ckpt` | ✅ ALL 21 evals DONE (`29121306..09`, `29121630..37`, `29123289/90`, `29124302..08`) → `plots/sanity_checks/diphon_sbm2_sampler_grid.csv` | — |
| Ablation 2 (`qm9_lr_steps`): DiPhon `qm9_pure` 2500 ep, val/250 | 🏃 `29124840` (`lr=2e-4`), `29124841` (`lr=2e-5`) — running cleanly (`29124738/39` failed on OmegaConf struct) | sync logs + compare 4 cells |
| Ablation 3 (`collab_bins_1000ep`): `n32_38` & `n58_82`, 1000 ep, `k=100`, val/200 | 🏃 `29124786`/`87` (DeFoG), `29124842`/`43` (DiPhon), ⏳ `29124790` (`floor_k100`) (`29124788/89` failed on OmegaConf) | sync + plot |
- DiPhon resumes (Dresden): `sbatch --dependency=afterany:<job> scripts/run_diphon_cluster.sh <run>` (collab_dense: `SKIP_REF=1`, `--mem=120G`; export `WANDB__SERVICE_WAIT=300` before sbatch).
- DiPhon inline CLI overrides (without editing `external/diphon`): always unwrap `OmegaConf.structured(MC())` via `cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(MC()), resolve=True))` so `cfg.general.name = ...` is allowed (avoids `ConfigAttributeError: Key 'name' not in 'GeneralConfig'`).

## 4. Key findings (updated 2026-12-16)
- **Exp 1 (DeFoG, 50-seed `MMD / floor`):** Strong H1 signal — Sparse sits at `1–4×` floor while Dense hits `6–110×` floor on Degree, `>120×` on ZINC/PROTEINS Orbit, `~50×` on ZINC Clustering, and `0%` vs `100%` validity on COLLAB.
- **Orbit MMD broken on COLLAB** (dense, sparse, collab_pure): collapses to constant `1/k + 1/n_test` (`0.02595 ± 7e-6` at `k=40`) due to RBF kernel saturation (`σ=30`). Don't report orbit for COLLAB.
- **MMD floor insight (`floor_distribution.png`):** `k=40/64` floors are 10–30× higher than full train-vs-test (`k=3,772`) due to deterministic `~1/k` biased-MMD diagonal self-similarity, not variance.
- **Paper sanity checks (code/eval verified — no implementation bug):**
  - DeFoG `tree` hits **92.5% V.U.N.** (`average_ratio = 1.33`) at ep 19,999 out of the box (matches ICML 2025 Table 1 `96.5%` tuned; overfits past ep 35k).
  - DiPhon official `checkpoint-sbm.ckpt` hits **81.25% `sbm_acc`** (`average_ratio = 5.68`) at `heun, eps_time=1e-4, eps_sde=1e-5` (vs. `64.1%` at repo default `eps_time=1e-3`).
- **DiPhon methodological findings (`plots/sanity_checks/diphon_sbm2_sampler_grid.csv`, `config_overview.png`):**
  1. **Repo/paper config mismatch:** Official `checkpoint-sbm.ckpt` was trained with **`lr = 2e-4`, `bs = 32`, `40,000` ep (`440k` steps)**, whereas committed `config_sbm_2comms.py` (which we copied into ALL Exp 1 & Exp 2 DiPhon configs!) is the **only** file in their repo with **`lr = 2e-5`** (`10×` smaller!), `bs = 64`, `10k` ep. All other 5 author configs use `lr = 2e-4`.
  2. **Intrinsic reverse-SDE fragility (full 3×3 log-spaced Heun grid on BOTH checkpoints):** Even on the authors' 40k-ep `checkpoint-sbm.ckpt`, shifting `eps_sde` by 10× from `1e-5` to `1e-4` (their winning `pa` value!) or `1e-6` crashes `sbm_acc` from **81.2% → 6.2%–12.5%** (`average_ratio 5.3–5.7 → 25–41`; `ours_ep1999`: **45.3% → 0–10.9%**). Author SDE params jump 5–7 orders of magnitude across datasets and differ between train (`_train`) and inference (`SamplerConfig`/`SDEConfig`) within the same dataset.
  3. **Inherent speed cost:** Forward Jacobi SDE has no tractable closed-form transition density (arXiv:2607.07232 Appendix E.1), forcing a 1,000-step Python loop per batch (`_perturb_data`, confirmed by `nvidia-smi dmon` alternating `sm=35%, mem=0%` with `sm=95%, mem=65%` on `29036015`) + 1,000-step Heun validation (`sm=90%`, 45–63% of walltime on big graphs) → **3–10× slower** than DeFoG on identical A30s (~5.3–7.2 days on L40S for 40k SBM epochs; paper omits wall-clock times, only lists 2× RTX 4090 + A100 80 GB).
- **Exp 2 (base pure datasets, 500 ep):** DeFoG nails `qm9_pure`, `zinc_pure`, `proteins_pure` right at `1×` floor in 50–250 ep, struggles on full `collab_pure` (`N≤200`); DiPhon (`lr=2e-5`) descends slowly on QM9/ZINC, stays flat on `proteins_pure` (only `188` train graphs → `6k` steps!), and beats DeFoG on `collab_pure`.
- **New analysis artifacts created 2026-12-16:** `plots/sanity_checks/{defog_tree.csv,diphon_sbm2.csv,diphon_sbm2_sampler_grid.csv,config_overview.png}`, `analysis/config_overview.py` (Panels A+B+C1/C2), `analysis/profile_diphon.py` (ready to run on `sc-hpc`), updated `scripts/exp2_pure/plot_val_metrics.py` (`4×5` base + `5×5` COLLAB bins, `"average_ratio"` fix for `zinc_pure`, both 50-seed `k=40/64` & full train-vs-test lines). Note: user does not want `plots/sanity_checks/README.md` (created then declined; remove if still present).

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
