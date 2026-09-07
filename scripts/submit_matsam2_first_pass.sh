#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
SAMPLE_LIST="${SAMPLE_LIST:-$TOPOMETA_ROOT/splits/val.txt}"
OUT="${OUT:-/raven/u/jiya/results/topometa/matsam2_val}"
LIMIT="${LIMIT:-}"
mkdir -p "$OUT/logs"
limit_args=()
if [[ -n "$LIMIT" ]]; then limit_args=(--limit "$LIMIT"); fi
quoted_limit=""
if ((${#limit_args[@]})); then quoted_limit="--limit $LIMIT"; fi
sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=matsam2-first
#SBATCH --partition=${PARTITION:-gpu1}
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=${WALLTIME:-08:00:00}
#SBATCH --output=$OUT/logs/%x-%j.out
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/matsam2_first_pass.py" \
  --images "$DATA_ROOT" \
  --sample-list "$SAMPLE_LIST" \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output "$OUT" \
  --method "${METHOD:-canny}" \
  --points-per-side "${POINTS_PER_SIDE:-32}" \
  --crop-layers "${CROP_LAYERS:-2}" \
  --grid-downscale "${GRID_DOWNSCALE:-3}" \
  --crop-overlap-ratio "${CROP_OVERLAP_RATIO:-0.5}" \
  --dedup-distance-px "${DEDUP_DISTANCE_PX:-3}" \
  --pred-iou-thresh "${PRED_IOU_THRESH:-0.90}" \
  --stability-score-thresh "${STABILITY_SCORE_THRESH:-0.92}" \
  --box-nms-thresh "${BOX_NMS_THRESH:-0.80}" \
  --crop-nms-thresh "${CROP_NMS_THRESH:-0.80}" \
  --points-per-batch "${POINTS_PER_BATCH:-256}" \
  $quoted_limit
EOF
