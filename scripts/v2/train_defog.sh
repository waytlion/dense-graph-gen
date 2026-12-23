#!/bin/bash
#SBATCH --job-name=v2_defog
#SBATCH --nodes=1
# v2 DeFoG training (cluster-neutral; Slurm options come from scripts/v2/queue_*.sh).
# Run dir external/DeFoG/outputs/v2/<exp>_s<seed>/ (ckpts in checkpoints/<exp>_s<seed>/, saved at val epochs);
# resumes from the newest epoch=*.ckpt; writes DONE when finished, so surplus chained jobs exit immediately.
# Note: DeFoG runs a full val sampling as Lightning sanity check at every job start.
# Usage (repo root): sbatch <cluster opts> scripts/v2/train_defog.sh <exp> <seed> [hydra overrides ...]
set -e
EXP=$1; SEED=$2; shift 2
NAME=${EXP}_s${SEED}
REPO=${SLURM_SUBMIT_DIR:-$HOME/dense-graph-gen}
WS=/data/horse/ws/tibo990i-defog_env
RUN=$REPO/external/DeFoG/outputs/v2/$NAME
[ -f $RUN/DONE ] && { echo "$NAME already DONE"; exit 0; }
CK=$(ls -1 $RUN/checkpoints/$NAME/epoch=*.ckpt 2>/dev/null | sort -t= -k2 -n | tail -1)
echo "Job $SLURM_JOB_ID: DeFoG $NAME on $(hostname) at $(date); resume=${CK:-none}; overrides: $*"
if [ -d $WS ]; then   # TU Dresden (Capella)
  export LD_LIBRARY_PATH=$WS/defog/lib:$LD_LIBRARY_PATH
  eval "$(conda shell.bash hook)"; conda activate $WS/defog
else                  # Leipzig sc-hpc
  source /software/all/Anaconda3/2024.02-1/etc/profile.d/conda.sh; conda activate defog
fi
export WANDB_MODE=offline
cd $REPO/external/DeFoG/src
python -u main.py +experiment=$EXP dataset=$EXP train.seed=$SEED general.name=$NAME general.wandb=offline \
  hydra.run.dir=$RUN ${CK:+"general.resume='$CK'"} "$@"
touch $RUN/DONE
echo "Job finished at $(date)"
