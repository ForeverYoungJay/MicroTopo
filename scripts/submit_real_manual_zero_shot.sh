#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi_manual/real_instance_gt/images}"
GT="${GT:-/raven/u/jiya/datasets/voronoi_manual/real_instance_gt/instance_masks}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
OUT="${OUT:-/raven/u/jiya/results/topometa/real_manual_zero_shot}"
WORKERS="${WORKERS:-4}"
SAMPLE_LIST="${SAMPLE_LIST:-$OUT/all_samples.txt}"

mkdir -p "$OUT/logs"
find "$DATA_ROOT" -maxdepth 1 \( -type l -o -type f \) | sed -n 's|.*/\(RG[0-9][0-9]*_[0-9]_[0-9]\)\.jpg$|\1|p' | sort -V > "$SAMPLE_LIST"
TOTAL="$(wc -l < "$SAMPLE_LIST")"
if [[ "$TOTAL" -eq 0 ]]; then
  echo "No RG images found in $DATA_ROOT" >&2
  exit 1
fi
CHUNK="$(( (TOTAL + WORKERS - 1) / WORKERS ))"

ZERO_JOB="$(sbatch --parsable --partition=gpu1 \
  --array="0-$((WORKERS - 1))%$WORKERS" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=04:00:00 \
  --job-name=rg-zero --output="$OUT/logs/%x-%A_%a.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
START=\$((SLURM_ARRAY_TASK_ID * $CHUNK))
python "$TOPOMETA_ROOT/scripts/batch_auto_segment.py" \
  --input "$DATA_ROOT" --config "$CONFIG" --checkpoint "$CHECKPOINT" \
  --output "$OUT" --points-per-side "${POINTS_PER_SIDE:-24}" \
  --sample-list "$SAMPLE_LIST" --start "\$START" --limit "$CHUNK" --skip-existing
EOF
)"

EVAL_JOB="$(sbatch --parsable --dependency="afterok:$ZERO_JOB" --partition=small \
  --cpus-per-task=2 --mem=12G --time=00:30:00 --job-name=rg-eval \
  --output="$OUT/logs/%x-%j.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/evaluate_instances.py" \
  --gt "$GT" --pred "$OUT" --output "$OUT/metrics.csv"
EOF
)"

printf 'samples=%s\nzero_shot_array_job=%s\nevaluation_job=%s\n' "$TOTAL" "$ZERO_JOB" "$EVAL_JOB"
