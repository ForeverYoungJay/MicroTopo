#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
IMAGES="${IMAGES:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
CONFIG="${CONFIG:-/raven/u/jiya/sam2/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
OUT="${OUT:-/raven/u/jiya/results/topometa/voronoi_oracle_prompt.csv}"
LIMIT="${LIMIT:-200}"
START="${START:-0}"
sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=04:00:00 \
  --job-name=topometa-oracle --output="${OUT%.csv}.%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/oracle_prompt_eval.py --images $IMAGES --gt $GT --config $CONFIG --checkpoint $CHECKPOINT --output $OUT --start $START --limit $LIMIT"
