#!/bin/bash
#SBATCH --partition=gpu-a30
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=abl_k256
#SBATCH --array=0-5
#SBATCH --output=logs/ablations/eval_k256_%A_%a.log
# Leipzig sc-hpc: re-eval every checkpoint of abl1 (qm9_lr_steps) + abl2 (collab_bins_1000ep) with k=256 samples vs test set.
# Resumable (skips finished ckpts). Usage (repo root): mkdir -p logs/ablations && sbatch scripts/ablations/eval_ckpts_k256.sh
set -e
K=256
# model:run_name:base_config[:epoch glob]  (tasks 6-9: Exp 2 500-ep runs, ep 499 only -> abl2 baseline; sbatch --array=6-9)
RUNS=(diphon:qm9_pure_lr2e-4_2500ep:qm9_pure diphon:qm9_pure_lr2e-5_2500ep:qm9_pure
      diphon:collab_n32_38_pure_1000ep:collab_n32_38_pure diphon:collab_n58_82_pure_1000ep:collab_n58_82_pure
      defog:collab_n32_38_pure_1000ep:collab_n32_38_pure defog:collab_n58_82_pure_1000ep:collab_n58_82_pure
      diphon:collab_n32_38_pure:collab_n32_38_pure:499 diphon:collab_n58_82_pure:collab_n58_82_pure:499
      defog:collab_n32_38_pure:collab_n32_38_pure:499 defog:collab_n58_82_pure:collab_n58_82_pure:499)
IFS=: read MODEL RUN BASE EP <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"; EP=${EP:-*}
REPO=${SLURM_SUBMIT_DIR:-$HOME/dense-graph-gen}
OUT=$REPO/outputs/ablations/k$K/${MODEL}_$RUN; mkdir -p $OUT

source /software/all/Anaconda3/2024.02-1/etc/profile.d/conda.sh && conda activate defog
export WANDB_MODE=offline WANDB__SERVICE_WAIT=300

if [ $MODEL = diphon ]; then
  cd $REPO/external/diphon; CKPTS=(checkpoints/$RUN/epoch=$EP.ckpt)
else
  cd $REPO/external/DeFoG/src; CKPTS=($REPO/external/DeFoG/outputs/2026-12-1[56]/*-$BASE-$RUN/checkpoints/$RUN/epoch=$EP.ckpt)
fi

for ckpt in "${CKPTS[@]}"; do
  ep=$(basename $ckpt .ckpt); ep=${ep#epoch=}
  echo "=== $MODEL $RUN epoch $ep ($(date))"
  if [ $MODEL = diphon ]; then
    [ -f $OUT/epoch$ep.json ] && continue
    python -u main.py gen --model $BASE --device cuda --checkpoint $ckpt --num-samples $K --sampling-batch-size 64 \
      --json-out $OUT/epoch$ep.json --save-graphs-path $OUT/epoch$ep.pkl --skip-size-ref
  else
    [ -f $OUT/epoch$ep/test_epoch0_res_0_general.txt ] && continue
    python main.py +experiment=$BASE dataset=$BASE "general.test_only='$ckpt'" \
      general.final_model_samples_to_generate=$K general.final_model_samples_to_save=0 \
      general.final_model_chains_to_save=0 general.wandb=offline hydra.run.dir=$OUT/epoch$ep
  fi
done
echo "done $(date)"
