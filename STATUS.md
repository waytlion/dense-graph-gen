# Project Status: Handoff Notes (updated 2026-12-23 ~14:15)

Every session reads this first (see AGENTS.md → Multi-session coordination) and updates it before ending.
**Current state only.** Findings, decisions (with why) and reference → `FINDINGS.md`.

---

## 1. Goal
- **H1 (current):** DeFoG/DiPhon perform worse on **dense, low-rank-width** graphs (cograph **joins**) than on **sparse** graphs from the same building blocks (cograph **unions**). **H2 (later):** decomposition-tree-first model (TD-GEN-style) does better. Open: rank-width the right notion? (PI)
- Exp 1 = cographs dense vs sparse (DeFoG + DiPhon, 4 base datasets × 2). Exp 2 = pure datasets (`qm9_pure`, `zinc_pure`, `proteins_pure`, `collab_pure` N≤200, 5 COLLAB size bins). Ablations: abl1 `qm9_lr_steps`, abl2 `collab_bins_1000ep` (both done incl. k=256).

## 2. Situation (2026-12-23 ~14:00): both clusters unreachable
- **TU Dresden:** all login nodes (capella, alpha, romeo, barnard) answer "Maintenance" since ~13:40 → downtime has started (~10 days per user). Queued jobs keep running.
- **Leipzig:** login01/02 port 22 time out since ~13:45 (VPN reconnect didn't help) → probably downtime too (unknown).
- **v2 production runs: NOT queued.** Everything is prepared (configs committed, scripts ready).

## 3. Next steps (when a cluster is reachable again)
1. **Check the v2 test runs** (seed 999, `cograph_collab_dense`, 3 epochs, val every epoch, chained to test resume):
   - Capella DiPhon `4698282` (TIMEOUT in epoch-0 val, no ckpt, MaxRSS 84 GB) → `4698283` (1h) → `4698362` (1h, must resume from `last.ckpt`). Logs `$WS/logs/v2_diphon_<id>.log`, ckpts `external/diphon/checkpoints/cograph_collab_dense_s999/`.
   - Leipzig DeFoG `29158126` (45 min) → `29158127` → `29158128` (must resume from newest `epoch=*.ckpt`). Logs `~/dense-graph-gen/logs/v2/defog_v2test_df*_<id>.log`. (First attempt `29157928` crashed in the sanity-check val: test override `samples_to_generate=8` < `samples_to_save=9` → IndexError in visualization; not an issue with real configs.)
   - Afterwards delete test outputs (`*_s999`).
2. **Pull v2 on Dresden** (`~/dense-graph-gen` is at `f069ad9` with untracked files that block `git pull`: move them to a backup dir first, like on Leipzig → `~/pre_pull_backup_20261223/`). Leipzig is already at `960fbb3` (DeFoG `585aa7c`, DiPhon `6ee7834`) but needs the newest `scripts/v2/*` (cluster-neutral rewrite, queue scripts) → `git pull`.
3. **Queue v2** (plan = option C, FINDINGS §2): `bash scripts/v2/queue_leipzig.sh` (DeFoG 17 runs + DiPhon 14 runs × seeds 0,1, chained 2-day jobs) and `bash scripts/v2/queue_capella.sh big` (3 big DiPhon COLLAB runs × 2 seeds). If Leipzig stays unusable: `queue_capella.sh all` (all DiPhon + 3 long DeFoG on Capella; remaining DeFoG later).
4. **Floors k=128** (Leipzig, running/queued before the outage): `29157939` (Exp 1 → `plots/exp1_cograph/val_metrics/floor_k128.csv`), `29157940` (Exp 2 → `plots/exp2_pure/val_metrics/floor_k128.csv`). Sync when done.
5. After v2 training: offline test pipeline (last ckpt), DiPhon post-hoc sampling grid (`eps_time`/`eps_sde`), later speed ideas (bf16, tabulated forward SDE; need PI OK).

## 4. Run states (2026-12-23 ~14:00)
| Run | State | Next |
|---|---|---|
| **Dresden** | | |
| v2 test DiPhon `4698283` / `4698362` | 🏃/⏳ (unverifiable) | check after downtime |
| DiPhon profiler `4697967` + no-plot sweep `4698271` | ✅ done → FINDINGS §1 2026-12-23 | — |
| v1 all (incl. Exp 1 DiPhon collab_sparse/dense killed by RAM) | ✅/❌ archived (`logs/diphon_v1/`, `external/DeFoG/outputs_v1/`, tag `exp-v1`) | superseded by v2 |
| **Leipzig** | | |
| v2 test DeFoG `29158126` → `27` → `28` | 🏃/⏳ (unverifiable) | check |
| floors k=128 `29157939` / `29157940` | 🏃 / ⏳ | sync |
| k=256 re-eval abl1+abl2 + Exp 2 ep-499, `floor_k256` | ✅ done, synced, tables in `plots/ablations/abl*_k256*` | — |

## 5. Uncommitted
- `plots/analysis/dataset_stats.png` (from another session, not mine).
