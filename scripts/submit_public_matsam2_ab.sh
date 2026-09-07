#!/usr/bin/env bash
# Source-faithful released MatSAM prompts, ported to frozen SAM2, plus Self-Prompt A/B.
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
RESULT_ROOT="${RESULT_ROOT:-/raven/u/jiya/results/topometa/public_matsam2_ab}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
mkdir -p "$RESULT_ROOT/logs"

for split in val test; do
  samples="$TOPOMETA_ROOT/splits/$split.txt"
  first="$RESULT_ROOT/$split/matsam_public_source"
  refined="$RESULT_ROOT/$split/self_prompt"
  metrics="$RESULT_ROOT/$split/metrics"
  mkdir -p "$first" "$refined" "$metrics"
  first_job=$(sbatch --parsable --job-name="matsrc-$split" --partition=gpu1 --gres=gpu:1 --mem=64G --time=04:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/matsam2_first_pass.py --images $DATA_ROOT --sample-list $samples --config $CONFIG --checkpoint $CHECKPOINT --output $first --profile public_source --method canny --points-per-side 32 --pred-iou-thresh 0.90 --stability-score-thresh 0.92 --box-nms-thresh 0.80 --crop-nms-thresh 0.80 --points-per-batch 256")
  refine_job=$(sbatch --parsable --dependency="afterok:$first_job" --job-name="matsrc-self-$split" --partition=gpu1 --gres=gpu:1 --mem=64G --time=04:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/self_prompt_matsam2.py --images $DATA_ROOT --initial-labels $first --sample-list $samples --config $CONFIG --checkpoint $CHECKPOINT --output $refined --min-quality-gain 0.02 --min-multiscale-gain 0.10 --min-boundary-gain 0.10 --min-area-ratio 0.40 --max-area-ratio 1.80")
  eval_job=$(sbatch --parsable --dependency="afterok:$refine_job" --job-name="matsrc-eval-$split" --partition=small --cpus-per-task=2 --mem=16G --time=01:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $first --sample-list $samples --output $metrics/matsam.csv; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $refined/refined --sample-list $samples --output $metrics/self_prompt.csv; python $TOPOMETA_ROOT/scripts/paired_bootstrap.py --baseline $metrics/matsam.csv --method $metrics/self_prompt.csv --metrics ari,dice,aji,pq,precision50,recall50,count_relative_error --output $metrics/bootstrap.csv")
  printf '%s\n' "split=$split source_first=$first_job self_prompt=$refine_job evaluation=$eval_job"
done
