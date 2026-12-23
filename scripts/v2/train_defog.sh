#!/bin/bash
#SBATCH --partition=gpu-a30
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=v2_defog
#SBATCH --output=logs/v2/defog_%x_%j.log
# v2 DeFoG training on Leipzig sc-hpc (A30, 2-day limit -> chain jobs with --dependency=afterany).
# Run dir external/DeFoG/outputs/v2/<exp>_s<seed>/ (ckpts in checkpoints/<exp>_s<seed>/); resumes from newest epoch=*.ckpt;
# writes DONE when training finished, so surplus chained jobs exit immediately.
# Usage (repo root, mkdir -p logs/v2): sbatch [-J name] [-t limit] [--dependency=afterany:<id>] scripts/v2/train_defog.sh <exp> <seed> [hydra overrides ...]
set -e
EXP=$1; SEED=$2; shift 2
NAME=${EXP}_s${SEED}
REPO=${SLURM_SUBMIT_DIR:-$HOME/dense-graph-gen}
RUN=$REPO/external/DeFoG/outputs/v2/$NAME
[ -f $RUN/DONE ] && { echo "$NAME already DONE"; exit 0; }
CK=$(ls -1 $RUN/checkpoints/$NAME/epoch=*.ckpt 2>/dev/null | sort -t= -k2 -n | tail -1)
echo "Job $SLURM_JOB_ID: DeFoG $NAME on $(hostname) at $(date); resume=${CK:-none}; overrides: $*"
source /software/all/Anaconda3/2024.02-1/etc/profile.d/conda.sh && conda activate defog
export WANDB_MODE=offline
cd $REPO/external/DeFoG/src
python -u main.py +experiment=$EXP dataset=$EXP train.seed=$SEED general.name=$NAME general.wandb=offline \
  hydra.run.dir=$RUN ${CK:+"general.resume='$CK'"} "$@"
touch $RUN/DONE
echo "Job finished at $(date)"
