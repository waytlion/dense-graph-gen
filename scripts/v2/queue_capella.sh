#!/bin/bash
# Queue v2 on TU Dresden Capella (H100, 7-day limit; 1 job + 1 safety job per run, surplus exits via DONE).
#   big (default): the 3 big DiPhon COLLAB runs x 2 seeds (rest runs on Leipzig, queue_leipzig.sh)
#   all          : all 17 DiPhon runs + the 3 long DeFoG runs x 2 seeds (if Leipzig is not used)
# Usage (repo root on a Capella login node): bash scripts/v2/queue_capella.sh [big|all]
set -e
cd ~/dense-graph-gen
MODE=${1:-big}
OPTS="-A p_scads_graphgen3d -p capella --exclude=c38 --licenses=horse --gres=gpu:1 -c 8 --mem=180G -t 7-00:00:00
      -o /data/horse/ws/tibo990i-defog_env/logs/v2_%x_%j.log"
chain() {  # <script> <prefix> <exp> <seed> <n_jobs> [overrides...]
  local script=$1 pre=$2 exp=$3 seed=$4 n=$5 prev="" id; shift 5
  for i in $(seq 1 $n); do
    id=$(sbatch --parsable $OPTS -J ${pre}_${exp}_s$seed ${prev:+--dependency=afterany:$prev} scripts/v2/$script $exp $seed "$@")
    prev=$id
  done
  echo "$pre $exp s$seed: $n jobs (last $prev) $*"
}
BIG="cograph_collab_dense cograph_collab_sparse collab_pure"
REST="cograph_qm9_dense cograph_qm9_sparse cograph_zinc_dense cograph_zinc_sparse cograph_proteins_dense
      cograph_proteins_sparse qm9_pure zinc_pure proteins_pure collab_n32_38_pure collab_n39_46_pure
      collab_n47_57_pure collab_n58_82_pure collab_n83_197_pure"
for s in 0 1; do
  for e in $BIG; do chain train_diphon.sh dp $e $s 2; done
  if [ $MODE = all ]; then
    for e in $REST; do chain train_diphon.sh dp $e $s 2; done
    for e in $BIG; do chain train_defog.sh df $e $s 2; done
  fi
done
squeue -u $USER -h | wc -l
