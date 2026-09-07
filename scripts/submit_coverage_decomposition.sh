#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
PRED="${PRED:-/raven/u/jiya/results/topometa/voronoi_zero_shot}"
OUT="${OUT:-/raven/u/jiya/results/topometa/voronoi_coverage_decomposition.csv}"
sbatch --partition=small --cpus-per-task=1 --mem=8G --time=00:20:00 \
  --job-name=topometa-coverage --output="${OUT%.csv}.%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/coverage_decomposition.py --gt $GT --pred $PRED --output $OUT"
