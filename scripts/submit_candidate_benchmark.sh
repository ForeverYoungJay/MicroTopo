#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
PRED="${PRED:-/raven/u/jiya/results/topometa/voronoi_zero_shot}"
OUT="${OUT:-/raven/u/jiya/results/topometa/voronoi_candidates_wsdt}"
METRICS="${METRICS:-/raven/u/jiya/results/topometa/voronoi_candidates_wsdt_metrics.csv}"
MIN_DISTANCE="${MIN_DISTANCE:-12}"
MIN_HEIGHT="${MIN_HEIGHT:-3}"
sbatch --partition=small --cpus-per-task=2 --mem=12G --time=01:00:00 \
  --job-name=topometa-candidates --output="${METRICS%.csv}.%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/candidate_benchmark.py --gt $GT --pred $PRED --output $OUT --metrics $METRICS --min-distance $MIN_DISTANCE --min-height $MIN_HEIGHT"
