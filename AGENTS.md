<output_verbosity_spec>
- Default: ≤5 concise bullet points
- Simple factual questions: ≤2 bullets <= 5 words!
- Lead with the answer. Give context only if it changes the answer!
- Answer the question asked; stop there!
- If the request is ambiguous, ask one question.
- define/describe all variables briefly when using
- Write minimal/lean code to avoid filling context unnecessarily
- NEVER add, edit, or modify any code files without explicitly proposing the change and getting user confirmation first!
- NEVER run any terminal commands or processes without explicit user permission first!
</output_verbosity_spec>

# Project context: Generative models for dense graphs with low rank-width

## Research goal
We study **graph generation** (learning a distribution p(G) over graphs from samples and generating new graphs) for **dense graphs with simple structure**, i.e. low **rank-width** (to be confirmed with the PI; rank-width is a graph-complexity parameter that, unlike treewidth, can be small for dense graphs).

- **Hypothesis 1:** Current state-of-the-art generators (e.g. DeFoG, DiGress, autoregressive models) perform poorly on dense, low-rank-width graphs.
- **Hypothesis 2:** A new model that exploits the decomposition structure (generating a decomposition tree, then the graph; inspired by TD-GEN) does better.

**Current phase: validating Hypothesis 1.** We train DeFoG on synthetic datasets and compare its performance on dense vs. sparse graphs that share the same building blocks.

## Background (minimal)
- **DeFoG** (Qin, Madeira, Thanou, Frossard; ICML 2025): discrete flow matching for graphs, built on the DiGress codebase. Currently among the strongest models on standard benchmarks (Planar, SBM, Tree).
- **Cograph operations:**
  - **Join:** put two graphs side by side and connect every node of A to every node of B.
  - **Union:** put two graphs side by side with no new edges.
  - Join keeps rank-width low, since rw(join(A, B)) ≤ max(rw(A), rw(B), 1).
- **Key property for validation:** a graph is a join of two (non-empty) graphs **iff its complement is disconnected**.


## Environment
- **Windows only** (since 2026-12). Repo: `D:\Data\projects\2026\dense-graph-gen`, shell: PowerShell. The old WSL copy (`~/projects/dense-graph-gen`) still exists but is not used; only copy files from it when needed.
- Local Python (`global-venv`) is for analysis/plotting only; no local `defog` env yet. Training and evaluation run only on the clusters, which have conda env **`defog`** (`external/DeFoG/environment.yaml`: PyTorch, PyG, graph-tool, RDKit; ORCA compiled in `external/DeFoG/src/analysis/orca/`).
- Sync cluster results via `scp`/`ssh` from PowerShell into the matching local folders (`logs/`, `external/DeFoG/outputs/`).
- Leipzig cluster: host alias `sc-hpc`, repo at `~/dense-graph-gen` (logs in `~/dense-graph-gen/logs/`).
- DeFoG uses Hydra; entry point `external/DeFoG/src/main.py`. Run from `external/DeFoG/src`:
  - quick test: `python main.py +experiment=debug`
  - example dataset: `python main.py +experiment=tree dataset=tree`
  - evaluate a checkpoint: add `general.test_only=<path/to/ckpt>`
- Larger training runs will happen on a Linux GPU cluster (TU Dresden `dataport1.hpc.tu-dresden.de`, user `tibo990i`, host alias `alpha`).
  - **CRITICAL SLURM Requirement:** ALL SLURM jobs MUST specify `#SBATCH --account=p_scads_graphgen3d`.
  - Cluster partition: `alpha` (always specify `--nodes=1`, `--gres=gpu:1`).
  - Workspace directory: `/data/horse/ws/tibo990i-defog_env` (contains `data/`, `defog_outputs/`, `logs/`).
  - Outputs and data are symlinked to the workspace to respect the 50 GB `$HOME` quota.
  - **WANDB_MODE:** All cluster batch scripts MUST `export WANDB_MODE=offline` before running Python, since interactive W&B login is unavailable in non-TTY SLURM jobs.

## Extending DeFoG with a new dataset (from the DeFoG README)
1. New file in `external/DeFoG/src/datasets/`, modelled on `spectre_dataset.py` (unattributed graphs), defining a PyG `Dataset` class and a `DatasetInfos` class.
2. Register the dataset in `external/DeFoG/src/main.py`.
3. Add a config in `external/DeFoG/configs/dataset/` (and an experiment config if needed).
4. Custom metrics go under `external/DeFoG/src/metrics/`.

## Implemented DeFoG Integration
- **Dataset Loader:** `external/DeFoG/src/datasets/cograph_dataset.py` defines `CographDataset` and `CographDataModule` (loads pre-split `.pt` adjacency matrices from `data/cograph_{dense,sparse}/`).
- **Configs & Optimization:** Dataset configs in `configs/dataset/cograph_{dense,sparse}.yaml`; experiment configs in `configs/experiment/cograph_{dense,sparse}.yaml` (500 epochs, learning rate $\eta = 0.0002$, batch size 256, 500 ODE steps). Reduced batch sizes used for larger graphs: Proteins (16) and COLLAB (8).
- **Metrics & Registration:** Registered in `external/DeFoG/src/main.py`. Topological validity (`is_valid_cograph_join`, `is_valid_cograph_union`, and 2-component connectivity) wired into `external/DeFoG/src/analysis/spectre_utils.py` (quadratic isomorphism bottleneck disabled).
- **Validity-Conditioned Subgraph MMD:** Added to `spectre_utils.py`: extracts constituent subgraphs from valid joins/unions and computes `subgraph_degree` and `subgraph_clustering` against reference subgraphs. Completed DeFoG checkpoints on the cluster should be evaluated offline (`general.test_only=<path/to/ckpt>`) to report subgraph MMD.
- **DeFoG Baseline Status:** All 8 runs (QM9, ZINC, PROTEINS, COLLAB for both dense and sparse) are 100% completed on cluster alpha.
- **Pure COLLAB Baseline:** Filtered to $N \le 200$ nodes (4,715 of 5,000 graphs, 94.3%). DeFoG uses `batch_size: 4`; DiPhon uses `max_node_num: 200`, `batch_size: 4`.

## Implemented DiPhon Integration
- **Codebase:** Added as submodule `external/diphon/` (Jacobi graph diffusion on graphons, tailored for dense graphs).
- **Optimization & Hyperparameters:** Learning rate $\eta = 0.00002$ ($2 \times 10^{-5}$, exactly $10\times$ smaller than DeFoG). Epoch budget set to **500 epochs** across all 8 variants with validation every 50 epochs to match DeFoG's evaluation schedule and exceed the paper's original optimization budget (78,500 steps vs 50,000 in the paper).
- **Data Export:** `scripts/export_cographs_for_diphon.py` converts `.pt` tensors to `.pkl` dicts of NetworkX graphs (`data/*.pkl`).
- **Configs:** Created for all 8 variants in `external/diphon/configs/` (`config_cograph_*.py`).
- **Metrics:** Subgraph extraction and validity-conditioned MMD (`subgraph_degree`, `subgraph_clustering`) wired in `external/diphon/src/metrics/val.py`.
- **Cluster Runner:** `scripts/run_diphon_cluster.sh` includes `export LD_PRELOAD=/usr/lib64/libgomp.so.1` to resolve the OpenMP runtime symbol collision (`GOMP_5.0 not found`).
- **SSH Multiplexing:** `ControlMaster auto` in `~/.ssh/config` allows agent commands to reuse an active interactive SSH session to `alpha` without password prompts.

## Conventions
- Our own code lives outside the submodule (`data_gen/`, `analysis/`). Changes inside `external/DeFoG/` are limited to dataset/config/registration/metrics files and are committed on the fork's `dense-graphs` branch; then the submodule pointer is committed in the main repo.
- Do not change DeFoG's model or training code silently; baselines must remain comparable.
- Never commit `data/`, `outputs/`, `wandb/`, checkpoints (`*.ckpt`) or build artefacts (e.g. the compiled `orca` binary).
- Fix random seeds; datasets must be reproducible from a seed and a config.

## Script & Folder Map
**Rule:** Check this map and generalize an existing script before creating a new one; update it whenever a script is added, renamed, or deleted.
- `data_gen/data_gen.py`: Base-graph loader/filter/WL-dedup (QM9/ZINC/PROTEINS/COLLAB), 80/10/10 split, and Exp 1 cograph join/union `.pt` generation.
- `analysis/`: `validate_dejoin.py` (stress-tests `dejoin_partition` under dropped join edges), `dataset_summary.py` (floor & per-graph stats tables + strip/median+IQR plots), `config_overview.py` (DeFoG vs DiPhon step-budget & hyperparam-spread figure), `profile_diphon.py` (CUDA-synced train/val sub-phase profiler with `--tf32`/`--compile-perturb`).
- `scripts/` (shared): `compute_floor.py` (fast train-vs-test MMD floor for Exp 1 & Exp 2), `export_cographs_for_diphon.py` (`.pt` → `.pkl`), `run_diphon_cluster.sh` (DiPhon SLURM train), `eval_defog_checkpoints.sh` (DeFoG SLURM eval), `plot_base_graphs.py`, `plot_generated_cographs.py`, `plot_samples.py` (legacy).
- `scripts/exp1_cograph/`: `eval_defog_curve.sh`, `eval_diphon_curve.sh`, `plot_val_metrics.py`.
- `scripts/exp2_pure/`: `prepare_pure_datasets.py` (all 4 pure `.pt`/`.pkl` datasets), `plot_val_metrics.py`.
- `scripts/utils.py`: shared helpers (`load_diphon`: DiPhon log parser → per-epoch val MMD df + ref).
- `scripts/ablations/` (outputs in `plots/ablations/abl<N>_<name>/`): `qm9_lr_steps.py` (abl1: DiPhon qm9_pure, lr 2e-5 vs 2e-4 × ep 499 vs 2499, MMD/floor table + curves), `collab_bins_1000ep.py` (abl2: DeFoG vs DiPhon on 2 COLLAB bins, 1000 ep, curves + MMD/floor tables), `eval_ckpts_k256.sh` (sc-hpc SLURM array: re-eval all abl1/abl2 ckpts + Exp 2 ep-499 ckpts with k=256).

## Multi-session coordination
Several agent sessions may work on this repo in parallel and cannot see each other's conversations.
- **Read `STATUS.md` first** (current state: next steps, run states, uncommitted work; keep it short). **`FINDINGS.md`** holds durable findings, key decisions (dated, one-line *why*) and reference ("how things work").
- **Update `STATUS.md` before ending a session** whenever you changed something others depend on (metrics, data, configs, job states): what changed, what it invalidates (e.g. "metrics changed → all cograph runs need re-eval"). Append new findings / key design decisions to `FINDINGS.md`.
- Before committing, check `git status` in the main repo **and both submodules**; stage files by name (never `git commit -a`) so other sessions' work in progress isn't swept in.

## Open questions (not yet decided)
- The exact definition of "simple structure": rank-width vs. another notion (to confirm with the PI).