#!/bin/bash
#SBATCH --account=p_scads_graphgen3d
#SBATCH --partition=capella
#SBATCH --exclude=c38
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=7-00:00:00
#SBATCH --job-name=v2_diphon
#SBATCH --output=/data/horse/ws/tibo990i-defog_env/logs/v2_diphon_%j.log
# v2 DiPhon training on Capella (H100). Resumes automatically from checkpoints/<model>_s<seed>/last.ckpt.
# Usage (repo root): sbatch [-J name] [-t limit] [--dependency=afterany:<id>] scripts/v2/train_diphon.sh <model> <seed> [key=value ...]
set -e
MODEL=$1; SEED=$2; shift 2
WS=/data/horse/ws/tibo990i-defog_env
REPO=${SLURM_SUBMIT_DIR:-$HOME/dense-graph-gen}
echo "Job $SLURM_JOB_ID: DiPhon $MODEL seed $SEED on $(hostname) at $(date); overrides: $*"
export LD_LIBRARY_PATH=$WS/defog/lib:$LD_LIBRARY_PATH LD_PRELOAD=/usr/lib64/libgomp.so.1
export WANDB_MODE=offline SKIP_REF=1   # ratios unused; avoids shared ref-cache races between seeds
eval "$(conda shell.bash hook)"; conda activate $WS/defog
cd $REPO/external/diphon
CKD=checkpoints/${MODEL}_s${SEED}
[ -f $CKD/DONE ] && { echo "${MODEL}_s${SEED} already DONE"; exit 0; }   # surplus chained jobs exit
python -u ../../scripts/v2/diphon_train.py $MODEL $SEED "$@"
touch $CKD/DONE
echo "Job finished at $(date)"
