#!/usr/bin/env bash
# Validation-only component ablations; test remains untouched for model selection.
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
INITIAL="${INITIAL:-/raven/u/jiya/results/topometa/matsam_selfprompt_ab/val/matsam}"
BASE_METRICS="${BASE_METRICS:-/raven/u/jiya/results/topometa/matsam_selfprompt_ab/val/metrics/matsam.csv}"
RESULT_ROOT="${RESULT_ROOT:-/raven/u/jiya/results/topometa/criticprompt_ablations}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
SAMPLES="$TOPOMETA_ROOT/splits/val.txt"
mkdir -p "$RESULT_ROOT/logs"

names=(no_scale no_boundary no_region no_topology positive_only negative_only)
args=(
  "--disable-scale"
  "--disable-boundary"
  "--disable-region"
  "--disable-topology"
  "--disable-negative"
  "--disable-positive"
)
for index in "${!names[@]}"; do
  name="${names[$index]}"; extra="${args[$index]}"; output="$RESULT_ROOT/$name"
  mkdir -p "$output/metrics"
  infer_job=$(sbatch --parsable --job-name="critic-$name" --partition=gpu1 --gres=gpu:1 --mem=64G --time=08:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/critic_prompt_sam2.py --images $DATA_ROOT --initial-labels $INITIAL --sample-list $SAMPLES --config $CONFIG --checkpoint $CHECKPOINT --output $output --max-iterations 4 --max-corrections-per-iteration 6 $extra")
  eval_job=$(sbatch --parsable --dependency="afterok:$infer_job" --job-name="eval-$name" --partition=small --mem=12G --time=01:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $output/refined --sample-list $SAMPLES --output $output/metrics/instances.csv; python $TOPOMETA_ROOT/scripts/evaluate_metrology.py --gt $GT --pred $output/refined --sample-list $SAMPLES --output $output/metrics/metrology.csv; python $TOPOMETA_ROOT/scripts/paired_bootstrap.py --baseline $BASE_METRICS --method $output/metrics/instances.csv --metrics ari,dice,aji,pq,count_relative_error --output $output/metrics/bootstrap.csv")
  printf '%s\n' "$name inference=$infer_job evaluation=$eval_job"
done
