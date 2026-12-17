#!/usr/bin/env bash
set -euo pipefail

BASE_JOB="${1:?usage: submit_matsam_paper_selfprompt.sh BASELINE_JOB_ID|none}"
TOPOMETA_ROOT="${TOPOMETA_ROOT:-/raven/u/jiya/TopoMeta-SAM2}"
MATSAM_ROOT="${MATSAM_ROOT:-/raven/u/jiya/matsam-official}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam_vit_h_4b8939.pth}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/raven/u/jiya/results/topometa/matsam_paper_reproduction}"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/self_prompt"
declare -A min_area=( [nbs2]=0 [nbs3]=0 [aza]=0 [uhcs]=2 )
declare -A max_area=( [nbs2]=50000 [nbs3]=50000 [aza]=15000 [uhcs]=250 )
declare -A max_gray=( [nbs2]=255 [nbs3]=255 [aza]=105 [uhcs]=255 )
declare -A proposal_mode=( [nbs2]=edge [nbs3]=otsu [aza]=otsu [uhcs]=otsu )
jobs=()
for dataset in nbs2 nbs3 aza uhcs; do
  dependency_args=()
  if [[ "$BASE_JOB" != "none" ]]; then
    dependency_args+=(--dependency="afterok:$BASE_JOB")
  fi
  job=$(sbatch --parsable "${dependency_args[@]}" \
    --job-name="self-$dataset" \
    --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
    --output="$OUTPUT_ROOT/logs/self-$dataset-%j.out" \
    --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/self_prompt_matsam2.py --backend sam1 --matsam-root $MATSAM_ROOT --checkpoint $CHECKPOINT --images $MATSAM_ROOT/dataset/$dataset/image --image-glob '*' --initial-labels $OUTPUT_ROOT/released_notebook/$dataset/instances --output $OUTPUT_ROOT/self_prompt/$dataset --min-quality-gain 0.02 --min-multiscale-gain 0.10 --min-boundary-gain 0.10 --min-area-ratio 0.40 --max-area-ratio 1.80 --final-min-area ${min_area[$dataset]} --final-max-area ${max_area[$dataset]} --final-max-gray ${max_gray[$dataset]} --positive-proposal-mode ${proposal_mode[$dataset]} --positive-appearance-gate")
  jobs+=("$job")
  echo "$dataset=$job"
done
dependency=$(IFS=:; echo "${jobs[*]}")
eval_job=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=matsam-eval --partition=small --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --output="$OUTPUT_ROOT/logs/eval-%j.out" \
  --wrap="source $TOPOMETA_ROOT/scripts/raven_env.sh; source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $ENV_PREFIX; python $TOPOMETA_ROOT/scripts/evaluate_matsam_public_selfprompt.py --matsam-root $MATSAM_ROOT --baseline-root $OUTPUT_ROOT/released_notebook --self-prompt-root $OUTPUT_ROOT/self_prompt --output $OUTPUT_ROOT/comparison")
echo "eval=$eval_job"
