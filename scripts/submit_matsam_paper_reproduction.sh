#!/usr/bin/env bash
set -euo pipefail

TOPOMETA_ROOT="${TOPOMETA_ROOT:-/raven/u/jiya/TopoMeta-SAM2}"
MATSAM_ROOT="${MATSAM_ROOT:-/raven/u/jiya/matsam-official}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam_vit_h_4b8939.pth}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/raven/u/jiya/results/topometa/matsam_paper_reproduction}"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"

mkdir -p "$OUTPUT_ROOT/logs"
sbatch --parsable \
  --job-name=matsam-paper \
  --partition=gpu \
  --gres=gpu:1 \
  --cpus-per-task=8 \
  --mem=64G \
  --time=04:00:00 \
  --output="$OUTPUT_ROOT/logs/matsam-paper-%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/reproduce_matsam_public.py --matsam-root $MATSAM_ROOT --checkpoint $CHECKPOINT --output $OUTPUT_ROOT/released_notebook"
