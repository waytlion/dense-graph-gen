# Findings, Decisions & Reference

Durable project knowledge (history). Current state / next steps / run states live in `STATUS.md`.
Append new entries **dated, newest first**, one line of *why* per decision. Only key findings/decisions, not every detail.

---

## 1. Findings

### 2026-12-23
- **DiPhon sampling is compute-bound on big graphs** (no-plot sweep, Capella H100, job `4698271`): per reverse step time grows ~linearly with sampler batch → batching gives only **1.3–1.5×**. s/graph: `cograph_collab_dense` 28 → 22 (bs 8 → 128, 25 GB); `collab_pure` 40 → 27 (bs 4 → 128, 31 GB); `cograph_proteins_dense` 9.9 → 7.0 (bs 16 → 256, 16 GB). QM9 (small) 10×. Earlier "4× on COLLAB" was a plotting-noise artifact. → val k=128 ≈ 47 min (COLLAB dense) / ≈ 60 min (`collab_pure`); test with 1000 samples ≈ 6–8 h per COLLAB ckpt.
- **v2 test run (DiPhon `cograph_collab_dense`, seed 999, Capella):** job 1 (25 min) hit the limit while computing epoch-0 val metrics (train ~10 min + val sampling 32 graphs ~12 min + dejoin metrics) → no ckpt yet; MaxRSS **84 GB** (v1 `--mem=120G`/32G explains the RAM kills; v2 requests 180G).
- **Datasets identical across clusters:** sha256 of all `data/cograph_*/{train,val,test}.pt` match between Dresden and Leipzig; `cograph_dense` ≡ `cograph_qm9_dense`, `cograph_sparse` ≡ `cograph_qm9_sparse` (Leipzig lacks the legacy `cograph_dense` dir). `zinc_pure`/`proteins_pure` copied Leipzig → Dresden (sha256 verified).
- **abl2 at k=256 (MMD/floor degree/clustering/spectre; ep 499 = Exp 2 500-ep run):** DeFoG n32_38 best at ep 499 (3.7/0.9/2.7) then worse (ep 999: 6.1/5.8/10.2); DeFoG n58_82 improves to ep 999 (11.1/1.0/8.2 → 2.7/0.9/2.1); DiPhon (lr 2e-5) slight improvement / flat (n32_38 19.6/4.1/24.6 → 11.6/3.8/19.4; n58_82 ~14/3/17–21). → optimal training length is dataset-dependent (supports step budget + saved ckpts).
- **DiPhon profile on Capella H100 (job `4697967`, torch 2.4, `--skip-val`):**
  - `cograph_dense` (QM9, bs 64, N 18): 337 ms/step, `perturb_data` 82%, GPU busy ~27%, ~47k kernels + 1066 host syncs/step (launch-bound). compile −23%, TF32+compile −27%, no-active-check −10% (syncs 1066 → 67), bs 256: +12%/step (3.5× faster/epoch). Sampling sweep: bs 64 → 1024 = 10× faster per graph (2.97 → 0.29 s/graph, 2.4 GB peak); plotting fixed cost 1–3 s/call.
  - `cograph_collab_dense` (bs 8, N 180): 507 ms/step, perturb 52%, fwd+bwd ~240 ms, GPU busy ~60%, peak 18 GB (bs 16: 36 GB, 720 ms/step). compile −16%, TF32+compile −18%, TF32 alone −1%, no-active-check −5%. Sampling sweep unreliable: `solve()` plotting = 19–36 s per call and noisy → follow-up with `--no-plot` (job `4698271`). Sampling at bs 32 ≈ 210–216 ms per reverse step (≈ bs 8 per-step time from v1 logs → ~4× per graph). every job gets filesystem "licenses" `cat,horse,narwhal,walrus` by default; `cat` had `Total=0` (maintenance) → jobs stuck `PD (Licenses)`. Fix: `--licenses=horse` (or `scontrol update job <id> Licenses=horse`).
- **`capella-interactive` = MIG slices only** (`h100_1g.12gb`, 1/7 H100, 2 CPU, 56 GB RAM per user) → useless for profiling/training.
- **Sampling batch size = train batch size:** DiPhon `Sampler.batch_size = cfg.sampler.batch_size` (falls back to `cfg.data.batch_size`, e.g. 8 on COLLAB dense → 64 val graphs = 8 sequential 1000-step rounds). DeFoG samples in chunks of `2 × train bs` (hard-coded in `graph_discrete_flow_model.py`).
- **DeFoG `tree` sanity check budget:** repo `tree.yaml` = 1000 ep × 2 steps/ep ≈ 2k steps; our run 50k ep ≈ 1e5 steps (in line with DeFoG planar/sbm ≈ 2e5); best at ep 20k ≈ 4e4 steps. → repo configs ≠ paper budgets for DeFoG too (why 50k was chosen originally is unrecorded).

### 2026-12-22
- **abl1 (`qm9_lr_steps`) at k=256 (MMD/floor, 17/20 ckpts):** at our 500-ep budget DiPhon lr 2e-5 is badly undertrained (ep 499: degree 15.5×, clustering 10.6×, orbit 177×) vs lr 2e-4 (2.5×, 2.5×, 39×). Both reach a similar best (2e-4 at ep ~1249: 1.8/2.3/8.9×; 2e-5 at ep ~1999: 1.5/2.4/11.5×); 2e-4 degrades afterwards (ep 2499: 5.2/4.4/34×). Still noisy at k=256 (degree 1.8 → 4.6 → 1.8). → all v1 DiPhon runs (2e-5, 500 ep) were far from DiPhon's best.
- **abl1 at k=64:** same picture (2e-4 @499 ≈ 2e-5 @2499).
- **abl2 (`collab_bins_1000ep`, k=100, MMD/floor, no orbit):** DeFoG beats DiPhon on both bins (~2–10× lower at ep 999). **Longer training (ep 599 → 999) does not clearly help** (`plots/ablations/abl2_collab_bins_1000ep/ep599_vs_ep999.csv`). k=256 re-eval pending to confirm. Ratios at different k are not comparable (smaller k → floor-ratio pulled toward 1).
- **Exp 2 (v1, ep 499, MMD/floor):** DeFoG ≈ 1–3× on QM9/ZINC/PROTEINS and COLLAB bins 1–4; DiPhon ZINC degree 236×, PROTEINS degree 160×, COLLAB bins degree/spectre 10–14×. COLLAB bin 5 (n83_197): DeFoG also degrades (degree 5.9×, spectre 10.5×). Full `collab_pure`: DeFoG ≈ DiPhon (degree 6.8 vs 6.9×, spectre ~15×) — earlier note "DiPhon beats DeFoG on collab_pure" no longer holds.
- **Validation noise:** k=40/64/100 val too noisy (values jump up to 6× between neighbouring ckpts; floor varies ~200× across seeds on orbit at k=64). Noise ∝ ~1/√k.
- **DiPhon authors (email):** model highly sensitive; they grid-searched only DiPhon's new params (Jacobi SDE / sampler) and kept DeFoG defaults otherwise.
- **Dresden Exp 1 DiPhon resumes:** `collab_sparse` (`4659232`) and `collab_dense` (`4659233`) killed by signal 9 (RAM; MaxRSS 27.5/32 GB and 85/120 GB) — our `--mem` was too low.

### up to 2026-12-16
- **Exp 1 (DeFoG, 50-seed `MMD / floor`):** strong H1 signal — sparse at `1–4×` floor, dense `6–110×` on degree, `>120×` on ZINC/PROTEINS orbit, `~50×` ZINC clustering, `0%` vs `100%` validity on COLLAB.
- **Orbit MMD broken on COLLAB** (dense, sparse, collab_pure): collapses to constant `1/k + 1/n_test` (`0.02595 ± 7e-6` at `k=40`) due to RBF kernel saturation (`σ=30`). Don't report orbit for COLLAB.
- **MMD floor:** `k=40/64` floors are 10–30× higher than full train-vs-test (`k=3,772`) due to deterministic `~1/k` biased-MMD self-similarity, not variance (`floor_distribution.png`).
- **Paper sanity checks (code/eval verified):** DeFoG `tree` **92.5% V.U.N.** at ep 19,999 (paper 96.5% tuned; overfits past ep 35k). DiPhon official `checkpoint-sbm.ckpt` **81.25% `sbm_acc`** at `heun, eps_time=1e-4, eps_sde=1e-5` (64.1% at repo default `eps_time=1e-3`).
- **DiPhon repo/paper mismatch:** official SBM ckpt trained with `lr=2e-4`, `bs=32`, 40k ep (440k steps); committed `config_sbm_2comms.py` (copied into ALL our v1 DiPhon configs) is the only repo config with `lr=2e-5`, `bs=64`, 10k ep. Other 5 author configs use `lr=2e-4`.
  - Ckpt location: only in old WSL copy `~/projects/dense-graph-gen/external/diphon/checkpoints/checkpoint-sbm.ckpt` (copy to `D:\` if needed). Stores **no config/hparams** (only weights, optimizer, loop state; dirpath `checkpoints/sbm_2comms_graphon`); lr 2e-4 read from optimizer state. SDE `alpha/beta/s` of the ckpt unverifiable; indirect: sampling with repo SDE (α=β=1, s=1) reaches 81% → probably trained with the same.
- **DiPhon forward noise doesn't reach the prior** (all author configs: α=β=1, s_min=s_max=1, N=1000): at t=1 edge entries average 0.68, non-edges 0.31; threshold at 0.5 still recovers 78% of edges (numpy sim of `_perturb_data`). Sampler starts from Uniform(0,1) (`sde.py:130`) → train/sample mismatch at t≈1; matters more the further density is from 0.5. Larger `s` would fix it but changes author hyperparameters → open question for PI.
- **DiPhon reverse-SDE fragility:** shifting `eps_sde` 10× (1e-5 → 1e-4 or 1e-6) crashes `sbm_acc` 81% → 6–12% even on the authors' ckpt. Author SDE params span 5–7 orders of magnitude across datasets.
- **DiPhon speed:** forward Jacobi SDE has no closed-form transition → 1000-step Python loop per batch (`_perturb_data`) + 1000-step Heun validation (45–63% of walltime on big graphs) → 3–10× slower than DeFoG on identical A30s.

## 2. Decisions

### 2026-12-23
- **v2 retraining of ALL Exp 1 + Exp 2 runs (DeFoG + DiPhon)** — why: v1 budgets far below author step budgets (`config_overview.png` Panel A) and DiPhon lr 2e-5 undertrained (abl1).
  - Budget **≥ 1e5 optimizer steps per run** (lower end of author configs/ckpt); runs already above keep their budget. Same budget for DeFoG and DiPhon (fairness).
  - DiPhon **lr 2e-4** (5/6 author configs + official ckpt).
  - **10 validations per run** (evenly spaced), **k=128** val samples; **pick best val checkpoint** for test (no extra k=256 re-eval step for now). Supersedes 12-22 "k=256, val 4× less often".
  - **Cluster split by model:** DiPhon → Dresden Capella H100 (slow model, fast GPU, request enough `--mem`, `--licenses=horse`); DeFoG → Leipzig A30. Queue everything before the ~10-day downtime (both clusters; queued jobs keep running) as chained, resumable jobs.
  - **Configs overwritten** (no `_v2` files); v1 = git tag `exp-v1`; v1 results kept locally in `plots/exp1_cograph_v1/`, `plots/exp2_pure_v1/`, `logs/diphon_v1/`, `external/DeFoG/outputs_v1/`.
  - Config rewrite **waits for profiler results** (epoch time → job chains, sampler batch size).
- **No big DiPhon hyperparameter grid** — why: weeks of GPU; instead lr fix + (later) cheap sampling-only grid (`eps_sde` × `eps_time`) on trained ckpts.
- **Profile DiPhon first** (`analysis/profile_diphon.py`, extended: dataloader/H2D, peak mem, torch.profiler, sampling batch sweep) — why: speed decides feasibility of v2.
- **STATUS.md / FINDINGS.md split** — why: keep STATUS short (read every session); history here.
- **v2 details (user, 2026-12-23 afternoon):**
  - Drop orbit MMD for all COLLAB variants (kernel saturation). **Test the last checkpoint** (as both authors do) → no best-ckpt criterion needed. Compute **k=128 floors** for all datasets.
  - **Test pipeline postponed** (all ckpts saved → offline test after downtime); DeFoG `final_model_samples_to_generate=128` so the built-in final test doesn't eat walltime.
  - DiPhon sampler: keep repo default `eps_time=1e-3` for training-time val (monitoring only); **post-hoc per-dataset sampling grid** (`eps_time`/`eps_sde`) on val set, then test with best — why: author values span 1e-7…3e-2, no universal value.
  - Speed: only **larger DiPhon `sampler.batch_size`** (config only; QM9 10× faster sampling at 16×). No DiPhon code edits (compile −16…23%, no-active-check −5…10%, TF32 ~0–2% not worth it / baseline comparability). Follow-up COLLAB sampling sweep with plotting disabled (current COLLAB sweep unreliable: plotting 20–35 s per `solve`, noisy).
  - **Validations:** 5 for COLLAB runs (val ≈ 47–60 min each at k=128), 10 for all others. DiPhon `sampler.batch_size` 64 on COLLAB, larger on small graphs (QM9 up to 1024). Speed levers beyond that (bf16, tabulated forward SDE = O(1) `perturb_data`, fewer sampling steps) **postponed until after the downtime** (method changes, need PI OK).
  - **v2 training budget (v1 → v2).** Rule: **≥ 1e5 optimizer steps** (steps/epoch = ceil(n_train / bs)); runs already above keep their v1 500 epochs; batch sizes per model as in v1 (each model at its own setting, like the authors). Epochs rounded up to 10. Values go into the configs.

    | Dataset (n_train) | DeFoG bs → v2 epochs (v1 steps) | DiPhon bs → v2 epochs (v1 steps) |
    |---|---|---|
    | Exp 1 QM9 dense/sparse (10,000) | 256 → **2500** (20k) | 64 → **640** (78.5k) |
    | Exp 1 ZINC dense/sparse (10,000) | 128 → **1270** (39.5k) | 32 → 500 (156k) |
    | Exp 1 PROTEINS dense/sparse (10,000) | 16 → 500 (312k) | 16 → 500 (312k) |
    | Exp 1 COLLAB dense/sparse (10,000) | 8 → 500 (625k) | 8 → 500 (625k) |
    | `qm9_pure` (1,681) | 256 → **14300** (3.5k) | 64 → **3710** (13.5k) |
    | `zinc_pure` (8,000) | 128 → **1590** (31.5k) | 32 → 500 (125k) |
    | `proteins_pure` (188) | 16 → **8340** (6k) | 16 → **8340** (6k) |
    | `collab_pure` (3,772) | 4 → 500 (471k) | 4 → 500 (471k) |
    | `collab_n32_38_pure` (848) | 32 → **3710** (13.5k) | 32 → **3710** |
    | `collab_n39_46_pure` (729) | 32 → **4350** (11.5k) | 32 → **4350** |
    | `collab_n47_57_pure` (684) | 16 → **2330** (21.5k) | 16 → **2330** |
    | `collab_n58_82_pure` (754) | 16 → **2090** (24k) | 16 → **2090** |
    | `collab_n83_197_pure` (754) | 4 → **530** (94.5k) | 4 → **530** |
  - **Cluster placement:** all DiPhon → Capella (single ≤7-day job each; longest COLLAB dense/sparse ≈ 3.8 d). DeFoG long runs (Exp 1 COLLAB dense/sparse, `collab_pure`) → Capella too (on Leipzig ≈ 5–6 d = 3–4 chained 2-day jobs, and DeFoG ckpts only at val epochs → ~½ day lost per job boundary); other 13 DeFoG runs → Leipzig A30 (< 2 days).
  - QM9 cograph datasets named `cograph_qm9_{dense,sparse}` in v2 (≡ legacy `cograph_dense`/`cograph_sparse`).
  - **2 seeds** per run. **Short test run with the real v2 submit scripts before queueing** (1–2 ep, 1 val, short limit to force a chained resume; worst cases DiPhon `cograph_collab_dense` on Capella, DeFoG `cograph_collab_dense` on Leipzig) — proposed by session dense-graph-gen-7e.

### 2026-12-22
- Local work Windows only (`D:\`), WSL unused (only to copy old files).
- Ablations renumbered: sampler grid = sanity check; **abl1 = `qm9_lr_steps`**, **abl2 = `collab_bins_1000ep`**; one output folder per ablation `plots/ablations/abl<N>_<name>/`.
- Ablation tables as MMD/floor; abl2 summary = ep 599 vs 999 at k=100 (enough to say longer training doesn't clearly help; k=256 confirms or we revisit).

### up to 2026-12-16
- **Dense graphs: only validity + `dejoin_*` metrics** (global MMDs dominated by join edges). Dejoin on **all** generated graphs (no validity filter); `validate_dejoin.py` passed.
- Ignore `*_ratio` keys. `SKIP_REF=1` for DiPhon *training* only (`gen` crashes on None refs at `main.py:573`).
- DeFoG samples with 1000 steps (yaml `sample_steps: 500` unused).

## 3. Reference: how things work
- **Data pipeline:** `data/<name>/{train,val,test}.pt` (on horse) is the source. DeFoG caches in `external/DeFoG/data/<name>/processed/` (symlink → `defog_data`), rebuilt via `source_fingerprint.txt`. DiPhon reads `data/<name>.pkl` (`scripts/export_cographs_for_diphon.py`; Exp 2 pure: `scripts/exp2_pure/prepare_pure_datasets.py`). Caches don't notice metric-code changes → delete DiPhon `ref_metrics` by hand.
- **Graph sizes:** cograph N = N_A + N_B. PROTEINS dense 61–93 (density 0.56), COLLAB dense 101–172 (density 0.69, ~5,800 edges). DiPhon pads to `max_node_num` (100 / 180).
- **Speed (measured, v1):** DeFoG COLLAB dense 7.5 min/epoch train + ~38 min per validation. DiPhon 16.5 min/epoch (PROTEINS dense), 20 min/epoch (COLLAB dense), excl. validation.
- **DiPhon profile, current v1 configs, no speed flags** (alpha A100, job `2410128`, 2026-12-23, log `$WS/logs/profile_diphon_2410128.log`):
  - `qm9_pure` (bs 64, N≤9): 667 ms/batch ≈ 18 s/epoch; `perturb_data` 85%, model fwd 5%, bwd+opt 10%. Val (k=64): 222 s (sampler 79%, metrics 21%).
  - `collab_n58_82_pure` (bs 16, N≤82): 766 ms/batch ≈ 37 s/epoch; `perturb_data` 75%, fwd 11%, bwd+opt 14%; peak mem 7.8/40 GB. Val (k=64): 1183 s ≈ 20 min (sampler 97%).
  - torch.profiler (collab): GPU busy ≈ 38% of an unprofiled step (292 ms GPU work / 766 ms; the printed "5% of wall" is profiler-inflated); ~93k tiny kernels (avg 6 µs) + ~3.2k host syncs per train step. `_perturb_data` ≈ 42 elementwise kernels × ~1000 loop steps (≈ 18 `mul`/step × 1000 matches profiler's 18.1k `mul`/train step) → ~13 µs wall per kernel vs ~5 µs GPU work → CPU-launch-/sync-bound, not GPU compute.
  - Absolute times vary ~30% between nodes (qm9: 896 vs 667 ms/batch); % split stable.
- **Eval speed:** DeFoG `test_only` draws `final_model_chains_to_save` (20) chain gifs → ~2h per dense ckpt; eval scripts set 0. Metric compute ~10–20 min at 1250 refs.
- **Reference sets:** we compare against 1250 test graphs; authors use 32–100.
- **DeFoG eval:** per-ckpt `scripts/exp1_cograph/eval_defog_curve.sh` (one hydra dir per ckpt). Recompute metrics without sampling: `general.generated_path=<generated_samples_rank0.pkl>`.
- **DiPhon eval:** `main.py gen --model <base cfg> --checkpoint <ckpt> --num-samples N [--sampling-batch-size B] --json-out ... --save-graphs-path ... --skip-size-ref` (uses EMA weights inside the given ckpt).
- **DiPhon inline overrides** (no edits to `external/diphon`): `cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(MC()), resolve=True))` then set fields (avoids `ConfigAttributeError`).
- **DiPhon resumes (Dresden):** `sbatch --dependency=afterany:<job> scripts/run_diphon_cluster.sh <run>` (collab_dense: `SKIP_REF=1`, more `--mem`; `export WANDB__SERVICE_WAIT=300`).
- **GPU memory (graph transformer, fp32):** ≈ L·B·n²·c·4 bytes + 2–4 GB (L=10, c≈2,300). n=200, B=4 → ~17–19 GB.
- **Dresden:** alpha login down → `login2.romeo.hpc.tu-dresden.de` or `tu-capella` (same `horse`). Login-node Python needs `LD_LIBRARY_PATH=$WS/defog/lib:$LD_LIBRARY_PATH` and `LD_PRELOAD=/usr/lib64/libgomp.so.1`. Paths: env `$WS/defog`, DeFoG outputs `$WS/defog_outputs/`, DiPhon ckpts `$WS/diphon_outputs/`, logs `$WS/logs/`, `WS=/data/horse/ws/tibo990i-defog_env`. Capella: `-p capella --exclude=c38 --licenses=horse`.
- **Leipzig (`sc-hpc`, needs Leipzig VPN):** repo `~/dense-graph-gen`; `-p gpu-a30 --gres=gpu:a30:1` (or `gpu-l40s`), CPU `cpu-zen3`; env: `source /software/all/Anaconda3/2024.02-1/etc/profile.d/conda.sh && conda activate defog`.
- **PowerShell → ssh:** PowerShell 5.1 mangles quotes/`$()` in `ssh host "..."`; pipe a script instead: `$s=(Get-Content x.sh -Raw) -replace "`r",""; ("true`n"+$s) | ssh host bash -s`.
- **Local plots:** `plots/exp1_cograph/val_metrics/<model>/` (`scripts/exp1_cograph/plot_val_metrics.py`), `plots/exp2_pure/val_metrics/` (`scripts/exp2_pure/plot_val_metrics.py`), ablations `plots/ablations/abl<N>_<name>/`.
