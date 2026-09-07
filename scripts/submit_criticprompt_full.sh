#!/usr/bin/env bash
# Submit full CriticPrompt-SAM2 val/test inference plus segmentation and metrology evaluation.
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_instance_gt/instance_masks}"
INITIAL_ROOT="${INITIAL_ROOT:-/raven/u/jiya/results/topometa/matsam_selfprompt_ab}"
RESULT_ROOT="${RESULT_ROOT:-/raven/u/jiya/results/topometa/criticprompt_full}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
AFTER="${AFTER:-}"
mkdir -p "$RESULT_ROOT/logs"
dependency=()
if [[ -n "$AFTER" ]]; then dependency=(--dependency="afterok:$AFTER"); fi

for split in val test; do
  samples="$TOPOMETA_ROOT/splits/$split.txt"
  initial="$INITIAL_ROOT/$split/matsam"
  output="$RESULT_ROOT/$split"
  mkdir -p "$output/metrics"
  infer_job=$(sbatch --parsable "${dependency[@]}" \
    --job-name="critic-$split" --partition=gpu1 --gres=gpu:1 --mem=64G --time=08:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/critic_prompt_sam2.py --images $DATA_ROOT --initial-labels $initial --sample-list $samples --config $CONFIG --checkpoint $CHECKPOINT --output $output --max-iterations 4 --max-corrections-per-iteration 6")
  eval_job=$(sbatch --parsable --dependency="afterok:$infer_job" \
    --job-name="critic-eval-$split" --partition=small --cpus-per-task=2 --mem=16G --time=01:00:00 \
    --output="$RESULT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_instances.py --gt $GT --pred $output/refined --sample-list $samples --output $output/metrics/instances.csv; python $TOPOMETA_ROOT/scripts/evaluate_metrology.py --gt $GT --pred $initial --sample-list $samples --output $output/metrics/initial_metrology.csv; python $TOPOMETA_ROOT/scripts/evaluate_metrology.py --gt $GT --pred $output/refined --sample-list $samples --output $output/metrics/metrology.csv; python $TOPOMETA_ROOT/scripts/paired_bootstrap.py --baseline $INITIAL_ROOT/$split/metrics/matsam.csv --method $output/metrics/instances.csv --metrics ari,dice,aji,pq,precision50,recall50,count_relative_error --output $output/metrics/instance_bootstrap.csv; python $TOPOMETA_ROOT/scripts/paired_bootstrap.py --baseline $output/metrics/initial_metrology.csv --method $output/metrics/metrology.csv --metrics count_relative_error,foreground_fraction_abs_error,mean_area_relative_error,mean_diameter_relative_error,median_diameter_relative_error,diameter_w1_normalized --output $output/metrics/metrology_bootstrap.csv; python $TOPOMETA_ROOT/scripts/evaluate_iterations.py --gt $GT --run $output --sample-list $samples --output $output/metrics/iteration_trajectory.csv")
  printf '%s\n' "split=$split inference=$infer_job evaluation=$eval_job"
done
