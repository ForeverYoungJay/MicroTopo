#!/usr/bin/env bash
# Submit controlled MatSAM-prompts versus MatSAM-prompts+Self-Prompt comparisons.
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
RESULT_ROOT="${RESULT_ROOT:-/raven/u/jiya/results/topometa/matsam_selfprompt_ab}"
AFTER="${AFTER:-}"
mkdir -p "$RESULT_ROOT/logs"

dependency_args=()
if [[ -n "$AFTER" ]]; then dependency_args=(--dependency="afterok:$AFTER"); fi

for split in val test; do
  sample_list="$TOPOMETA_ROOT/splits/$split.txt"
  first_dir="$RESULT_ROOT/$split/matsam"
  refined_root="$RESULT_ROOT/$split/self_prompt"
  mkdir -p "$first_dir" "$refined_root" "$RESULT_ROOT/$split/metrics"
  first_job=$(sbatch --parsable "${dependency_args[@]}" \
    --job-name="matsam-$split" --partition=gpu1 --gres=gpu:1 --mem=64G --time=16:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/matsam2_first_pass.py --images $DATA_ROOT --sample-list $sample_list --config $CONFIG --checkpoint $CHECKPOINT --output $first_dir --method canny --points-per-side 32 --crop-layers 2 --grid-downscale 3 --crop-overlap-ratio 0.5 --dedup-distance-px 3 --pred-iou-thresh 0.90 --stability-score-thresh 0.92 --box-nms-thresh 0.80 --crop-nms-thresh 0.80 --points-per-batch 256")
  refine_job=$(sbatch --parsable --dependency="afterok:$first_job" \
    --job-name="selfprompt-$split" --partition=gpu1 --gres=gpu:1 --mem=64G --time=08:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/self_prompt_matsam2.py --images $DATA_ROOT --sample-list $sample_list --config $CONFIG --checkpoint $CHECKPOINT --initial-labels $first_dir --output $refined_root --min-quality-gain 0.02 --min-multiscale-gain 0.10 --min-boundary-gain 0.10 --min-area-ratio 0.40 --max-area-ratio 1.80")
  eval_job=$(sbatch --parsable --dependency="afterok:$refine_job" \
    --job-name="matsam-eval-$split" --partition=small --cpus-per-task=2 --mem=16G --time=01:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $first_dir --sample-list $sample_list --output $RESULT_ROOT/$split/metrics/matsam.csv; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $refined_root/refined --sample-list $sample_list --output $RESULT_ROOT/$split/metrics/matsam_selfprompt.csv; python $TOPOMETA_ROOT/scripts/paired_bootstrap.py --baseline $RESULT_ROOT/$split/metrics/matsam.csv --method $RESULT_ROOT/$split/metrics/matsam_selfprompt.csv --metrics ari,dice,aji,pq,precision50,recall50,count_relative_error --output $RESULT_ROOT/$split/metrics/paired_bootstrap.csv")
  printf '%s\n' "split=$split first_pass=$first_job self_prompt=$refine_job evaluate=$eval_job"
done
