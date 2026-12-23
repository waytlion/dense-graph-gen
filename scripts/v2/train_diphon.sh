#!/bin/bash
#SBATCH --job-name=v2_diphon
#SBATCH --nodes=1
# v2 DiPhon training (cluster-neutral; Slurm options come from scripts/v2/queue_*.sh).
# Resumes automatically from external/diphon/checkpoints/<model>_s<seed>/last.ckpt; writes DONE when finished.
# Usage (repo root): sbatch <cluster opts> scripts/v2/train_diphon.sh <model> <seed> [key=value ...]
set -e
MODEL=$1; SEED=$2; shift 2
REPO=${SLURM_SUBMIT_DIR:-$HOME/dense-graph-gen}
WS=/data/horse/ws/tibo990i-defog_env
echo "Job $SLURM_JOB_ID: DiPhon $MODEL seed $SEED on $(hostname) at $(date); overrides: $*"
if [ -d $WS ]; then   # TU Dresden (Capella)
  export LD_LIBRARY_PATH=$WS/defog/lib:$LD_LIBRARY_PATH LD_PRELOAD=/usr/lib64/libgomp.so.1
  eval "$(conda shell.bash hook)"; conda activate $WS/defog
else                  # Leipzig sc-hpc
  source /software/all/Anaconda3/2024.02-1/etc/profile.d/conda.sh; conda activate defog
fi
export WANDB_MODE=offline SKIP_REF=1   # ratios unused; avoids shared ref-cache races between seeds
cd $REPO/external/diphon
CKD=checkpoints/${MODEL}_s${SEED}
[ -f $CKD/DONE ] && { echo "${MODEL}_s${SEED} already DONE"; exit 0; }   # surplus chained jobs exit
python -u ../../scripts/v2/diphon_train.py $MODEL $SEED "$@"
touch $CKD/DONE
echo "Job finished at $(date)"
