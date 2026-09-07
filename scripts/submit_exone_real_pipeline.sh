#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
IMAGES="${IMAGES:-/raven/u/jiya/datasets/exone/Grains}"
ZERO_SHOT="${ZERO_SHOT:-/raven/u/jiya/results/topometa/exone_zero_shot}"
CANDIDATES="${CANDIDATES:-/raven/u/jiya/results/topometa/exone_candidates_d20}"
REPROMPT="${REPROMPT:-/raven/u/jiya/results/topometa/exone_reprompt_box56_raw}"
AUDITED="${AUDITED:-/raven/u/jiya/results/topometa/exone_auditor_03}"
MODEL="${MODEL:-/raven/u/jiya/results/topometa/repair_auditor.json}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
WORKERS="${WORKERS:-4}"
RESULTS="${RESULTS:-/raven/u/jiya/results/topometa}"
SAMPLE_LIST="${SAMPLE_LIST:-$RESULTS/exone_all.txt}"
LOGS="${LOGS:-$RESULTS/exone_real_pipeline_logs}"

mkdir -p "$LOGS" "$CANDIDATES" "$REPROMPT" "$AUDITED"
find "$IMAGES" -maxdepth 1 -type f -name '*.png' -printf '%f\n' \
  | sed 's/\.png$//' | sort > "$SAMPLE_LIST"
TOTAL="$(wc -l < "$SAMPLE_LIST")"
CHUNK="$(( (TOTAL + WORKERS - 1) / WORKERS ))"

REPROMPT_JOB="$(sbatch --parsable --partition=gpu1 \
  --array="0-$((WORKERS - 1))%$WORKERS" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
  --job-name=exone-reprompt --output="$LOGS/%x-%A_%a.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
START=\$((SLURM_ARRAY_TASK_ID * $CHUNK))
python "$TOPOMETA_ROOT/scripts/generate_candidates.py" \
  --images "$IMAGES" --predictions "$ZERO_SHOT" --output "$CANDIDATES" \
  --manifest "$RESULTS/exone_candidates_manifest_\${SLURM_ARRAY_TASK_ID}.csv" \
  --sample-list "$SAMPLE_LIST" --start "\$START" --limit "$CHUNK" \
  --min-distance 20 --min-height 3 --smoothing-sigma 2 --skip-existing
python "$TOPOMETA_ROOT/scripts/realistic_reprompt.py" \
  --images "$IMAGES" --candidates "$CANDIDATES" \
  --config "$CONFIG" --checkpoint "$CHECKPOINT" --output "$REPROMPT" \
  --box-size 56 --sample-list "$SAMPLE_LIST" --start "\$START" --limit "$CHUNK" \
  --keep-all-components --skip-existing
EOF
)"

AUDIT_JOB="$(sbatch --parsable --dependency="afterok:$REPROMPT_JOB" --partition=gpu1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=24G --time=00:15:00 --job-name=exone-audit \
  --output="$LOGS/%x-%j.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/repair_auditor.py" apply \
  --images "$IMAGES" --candidates "$CANDIDATES" --reprompt "$REPROMPT" \
  --sample-list "$SAMPLE_LIST" --model "$MODEL" --output "$AUDITED" --threshold 0.3
python "$TOPOMETA_ROOT/scripts/summarize_real_deployment.py" \
  --sample-list "$SAMPLE_LIST" --zero-shot "$ZERO_SHOT" --candidates "$CANDIDATES" \
  --reprompt "$REPROMPT" --audited "$AUDITED" \
  --output-csv "$RESULTS/exone_real_deployment.csv" \
  --output-json "$RESULTS/exone_real_deployment_summary.json"
EOF
)"

printf 'candidate_generation=inline_per_gpu_worker\nreprompt_array_job=%s\nauditor_job=%s\n' \
  "$REPROMPT_JOB" "$AUDIT_JOB"
