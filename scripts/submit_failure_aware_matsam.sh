#!/usr/bin/env bash
set -euo pipefail

TOPOMETA_ROOT="${TOPOMETA_ROOT:-/raven/u/jiya/TopoMeta-SAM2}"
MATSAM_ROOT="${MATSAM_ROOT:-/raven/u/jiya/matsam-official}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam_vit_h_4b8939.pth}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/raven/u/jiya/results/topometa/matsam_paper_reproduction}"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/failure_aware_v3"
declare -A min_area=( [nbs2]=0 [nbs3]=0 [aza]=0 [uhcs]=2 )
declare -A max_area=( [nbs2]=50000 [nbs3]=50000 [aza]=15000 [uhcs]=250 )
declare -A max_gray=( [nbs2]=255 [nbs3]=255 [aza]=105 [uhcs]=255 )
declare -A proposal_mode=( [nbs2]=edge [nbs3]=otsu [aza]=otsu [uhcs]=otsu )
jobs=()
for dataset in nbs2 nbs3 aza uhcs; do
  job=$(sbatch --parsable \
    --job-name="failure-$dataset" \
    --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
    --output="$OUTPUT_ROOT/logs/failure-$dataset-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/failure_aware_matsam.py --matsam-root $MATSAM_ROOT --checkpoint $CHECKPOINT --images $MATSAM_ROOT/dataset/$dataset/image --initial-labels $OUTPUT_ROOT/released_notebook/$dataset/instances --output $OUTPUT_ROOT/failure_aware_v3/$dataset --proposal-mode ${proposal_mode[$dataset]} --prompt-budget 120 --max-actions 12 --final-min-area ${min_area[$dataset]} --final-max-area ${max_area[$dataset]} --final-max-gray ${max_gray[$dataset]}")
  jobs+=("$job")
  echo "$dataset=$job"
done
dependency=$(IFS=:; echo "${jobs[*]}")
eval_job=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=failure-eval --partition=small --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --output="$OUTPUT_ROOT/logs/failure-eval-%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; cd $TOPOMETA_ROOT/scripts; python evaluate_regret_free_actions.py --matsam-root $MATSAM_ROOT --baseline-root $OUTPUT_ROOT/released_notebook --regret-free-root $OUTPUT_ROOT/failure_aware_v3 --output $OUTPUT_ROOT/failure_aware_v3_comparison")
echo "eval=$eval_job"
