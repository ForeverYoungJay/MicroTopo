#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATASET="${DATASET:-/raven/u/jiya/datasets/voronoi_manual/real_instance_gt}"
IMAGES="${IMAGES:-$DATASET/images}"
GT="${GT:-$DATASET/instance_masks}"
ZERO_SHOT="${ZERO_SHOT:-/raven/u/jiya/results/topometa/real_manual_zero_shot}"
RESULTS="${RESULTS:-/raven/u/jiya/results/topometa/real_manual_test72}"
CANDIDATES="${CANDIDATES:-$RESULTS/candidates}"
REPROMPT="${REPROMPT:-$RESULTS/reprompt_box56_raw}"
AUDITED="${AUDITED:-$RESULTS/auditor_03}"
MODEL="${MODEL:-/raven/u/jiya/results/topometa/repair_auditor.json}"
SAMPLE_LIST="${SAMPLE_LIST:-$RESULTS/test_samples.txt}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"

python "$TOPOMETA_ROOT/scripts/repair_auditor.py" apply \
  --images "$IMAGES" --candidates "$CANDIDATES" --reprompt "$REPROMPT" \
  --sample-list "$SAMPLE_LIST" --model "$MODEL" --output "$AUDITED" --threshold 0.3

for stage in zero_shot candidates reprompt auditor; do
  case "$stage" in
    zero_shot) prediction="$ZERO_SHOT" ;;
    candidates) prediction="$CANDIDATES" ;;
    reprompt) prediction="$REPROMPT" ;;
    auditor) prediction="$AUDITED" ;;
  esac
  python "$TOPOMETA_ROOT/scripts/evaluate_instances.py" \
    --gt "$GT" --pred "$prediction" --sample-list "$SAMPLE_LIST" \
    --output "$RESULTS/${stage}_instance_metrics.csv"
  python "$TOPOMETA_ROOT/scripts/evaluate_metrology.py" \
    --gt "$GT" --pred "$prediction" --sample-list "$SAMPLE_LIST" \
    --output "$RESULTS/${stage}_metrology_metrics.csv"
done
