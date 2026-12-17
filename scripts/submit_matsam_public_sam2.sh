#!/usr/bin/env bash
set -euo pipefail

TOPOMETA_ROOT="${TOPOMETA_ROOT:-/raven/u/jiya/TopoMeta-SAM2}"
MATSAM_ROOT="${MATSAM_ROOT:-/raven/u/jiya/matsam-official}"
SAM2_REPO="${SAM2_REPO:-/raven/u/jiya/sam2}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/raven/u/jiya/results/topometa/matsam_paper_reproduction/sam2}"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
mkdir -p "$OUTPUT_ROOT/logs"

declare -A points=( [nbs2]=51 [nbs3]=54 [aza]=32 [uhcs]=80 )
declare -A methods=( [nbs2]=canny [nbs3]=otsu [aza]=otsu [uhcs]=otsu )
declare -A pred=( [nbs2]=0.92 [nbs3]=0.90 [aza]=0.85 [uhcs]=0.88 )
declare -A stability=( [nbs2]=0.95 [nbs3]=0.92 [aza]=0.88 [uhcs]=0.90 )
declare -A nms=( [nbs2]=0.90 [nbs3]=0.72 [aza]=0.70 [uhcs]=0.70 )
jobs=()
for dataset in nbs2 nbs3 aza uhcs; do
  mkdir -p "$OUTPUT_ROOT/$dataset"
  job=$(sbatch --parsable --job-name="sam2-$dataset" --partition=gpu1 --gres=gpu:1 \
    --cpus-per-task=8 --mem=64G --time=04:00:00 --output="$OUTPUT_ROOT/logs/%x-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/matsam2_first_pass.py --images $MATSAM_ROOT/dataset/$dataset/image --config $CONFIG --checkpoint $CHECKPOINT --output $OUTPUT_ROOT/$dataset --profile public_source --method ${methods[$dataset]} --points-per-side ${points[$dataset]} --pred-iou-thresh ${pred[$dataset]} --stability-score-thresh ${stability[$dataset]} --box-nms-thresh ${nms[$dataset]} --crop-nms-thresh ${nms[$dataset]} --points-per-batch 256")
  jobs+=("$job")
  echo "$dataset=$job"
done
dependency=$(IFS=:; echo "${jobs[*]}")
eval_job=$(sbatch --parsable --dependency="afterok:$dependency" --job-name=sam2-paper-eval \
  --partition=small --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --output="$OUTPUT_ROOT/logs/eval-%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_matsam_public_sam2.py --matsam-root $MATSAM_ROOT --predictions $OUTPUT_ROOT --output $OUTPUT_ROOT/metrics")
echo "eval=$eval_job"
