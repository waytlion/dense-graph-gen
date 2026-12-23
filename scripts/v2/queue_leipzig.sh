#!/bin/bash
# Queue v2 on Leipzig sc-hpc (A30, 2-day limit -> chains with afterany; surplus jobs exit via DONE).
#   DeFoG: all 17 runs x 2 seeds.  DiPhon: all except the 3 big COLLAB runs (those go to Capella, queue_capella.sh).
# Usage (repo root on sc-hpc): bash scripts/v2/queue_leipzig.sh [defog|diphon|all]   (default all)
set -e
cd ~/dense-graph-gen; mkdir -p logs/v2
WHAT=${1:-all}
OPTS="-p gpu-a30 --gres=gpu:a30:1 -c 8 --mem=96G -t 2-00:00:00 -o logs/v2/%x_%j.log"
chain() {  # <script> <prefix> <exp> <seed> <n_jobs> [overrides...]
  local script=$1 pre=$2 exp=$3 seed=$4 n=$5 prev="" id; shift 5
  for i in $(seq 1 $n); do
    id=$(sbatch --parsable $OPTS -J ${pre}_${exp}_s$seed ${prev:+--dependency=afterany:$prev} scripts/v2/$script $exp $seed "$@")
    prev=$id
  done
  echo "$pre $exp s$seed: $n jobs (last $prev) $*"
}
DEFOG_LONG="cograph_collab_dense cograph_collab_sparse collab_pure"   # est. 5-6 d on A30
BINS="collab_n32_38_pure collab_n39_46_pure collab_n47_57_pure collab_n58_82_pure collab_n83_197_pure"
SHORT="cograph_qm9_dense cograph_qm9_sparse cograph_zinc_dense cograph_zinc_sparse qm9_pure zinc_pure proteins_pure $BINS"
for s in 0 1; do
  if [ $WHAT != diphon ]; then
    for e in $DEFOG_LONG; do chain train_defog.sh df $e $s 4; done
    for e in cograph_proteins_dense cograph_proteins_sparse $SHORT; do chain train_defog.sh df $e $s 2; done
  fi
  if [ $WHAT != defog ]; then
    for e in cograph_proteins_dense cograph_proteins_sparse; do chain train_diphon.sh dp $e $s 4; done   # 312k steps
    for e in $SHORT; do
      if [ $e = collab_n83_197_pure ]; then chain train_diphon.sh dp $e $s 2 sampler.batch_size=32  # N<=197: bs 128 > 24 GB A30
      else chain train_diphon.sh dp $e $s 2; fi
    done
  fi
done
squeue -u $USER -h | wc -l
