# Project Status: Handoff Notes (updated 2026-12-23)

Every session reads this first (see AGENTS.md → Multi-session coordination) and updates it before ending.
**Current state only.** Findings, decisions (with why) and reference → `FINDINGS.md`.

---

## 1. Goal
- **H1 (current):** DeFoG/DiPhon perform worse on **dense, low-rank-width** graphs (cograph **joins**) than on **sparse** graphs from the same building blocks (cograph **unions**). **H2 (later):** decomposition-tree-first model (TD-GEN-style) does better. Open: rank-width the right notion? (PI)
- Exp 1 = cographs dense vs sparse (DeFoG + DiPhon, 4 base datasets × 2). Exp 2 = pure datasets (`qm9_pure`, `zinc_pure`, `proteins_pure`, `collab_pure` N≤200, 5 COLLAB size bins). Ablations: abl1 `qm9_lr_steps`, abl2 `collab_bins_1000ep`.

## 2. Next steps (in order)
1. **DiPhon profiling (Capella `4697947`, PD):** `analysis/profile_diphon.py` on `cograph_dense` + `cograph_collab_dense` × {baseline, tf32, compile, tf32+compile}, `--skip-val`, log `$WS/logs/prof_diphon_4697947.log`. A review agent checked the script. → decide speed levers + DiPhon `sampler.batch_size` per dataset.
2. **v2 retraining (plan in FINDINGS §2, 2026-12-23):** after profiling, rewrite configs (≥1e5 steps, DiPhon lr 2e-4, 10 vals, k=128), sync missing data (pure `.pkl` → Dresden; check Exp 1 cograph data on Leipzig for DeFoG), write chained resumable submit scripts (Capella: `--licenses=horse`, enough `--mem`), **queue everything before the ~10-day downtime (from ~2026-12-25)**.
3. **abl2 k=256:** remaining DiPhon ckpts (`29150260_2/3`, `29150313_7`) → sync `outputs/ablations/k256/` (JSON/TXT) into `logs/ablations/k256/`, run `python scripts/ablations/collab_bins_1000ep.py --k 256` (abl1: `qm9_lr_steps.py --k 256`, re-run once all 20 ckpts synced).
4. **Commit** local work (stage by name; check both submodules): v1 folder moves, k256 switches, profiler extension, `FINDINGS.md`, DeFoG `.gitignore` (`outputs_v1/`, on fork branch `dense-graphs`). Pending wording for `plots/readme.txt` `*_v2` line.

## 3. Run states (verified 2026-12-23)
| Run | State | Next |
|---|---|---|
| **Dresden** | | |
| DiPhon profiler `4697947` (capella, 1h, `Licenses=horse`) | ⏳ PD | read log, decide levers |
| v1 Exp 1 DiPhon `proteins_dense` `4659231` | ✅ done (ep 499) | superseded by v2 |
| v1 Exp 1 DiPhon `collab_sparse` `4659232` / `collab_dense` `4659233` | ❌ killed (RAM), last ckpt ep 399 / 199 | not resumed (v2 replaces) |
| v1 everything else (DeFoG 8 cographs, dejoin re-evals, floors) | ✅ done, synced (`logs/diphon_v1/`, `external/DeFoG/outputs_v1/`) | — |
| **Leipzig** (needs Leipzig VPN) | | |
| k=256 re-eval abl1+abl2 `29150260_[0-5]` + Exp 2 ep-499 `29150313_[6-9]`, `floor_k256` `29150261` | 🏃/✅ partly synced (abl1 17/20) | sync rest, re-table |
| v1 Exp 2 DeFoG/DiPhon (all), abl1, abl2, sanity checks | ✅ done, synced | — |

## 4. Uncommitted (2026-12-23)
- `git mv plots/exp{1_cograph,2_pure}` → `*_v1`; untracked/ignored moves `logs/diphon_v1/`, `external/DeFoG/outputs_v1/`; tag `exp-v1` set on `0967510`.
- `analysis/profile_diphon.py` (extended), `scripts/utils.py` (`load_reeval`), `scripts/ablations/{qm9_lr_steps,collab_bins_1000ep}.py` (`--k 256`), `plots/ablations/{floor_k256.csv,abl1_qm9_lr_steps/qm9_lr_steps_k256.*}`, `external/DeFoG/.gitignore`, `STATUS.md`, `FINDINGS.md`.
