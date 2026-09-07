#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATASET="${DATASET:-/raven/u/jiya/datasets/voronoi_manual/real_instance_gt}"
IMAGES="${IMAGES:-$DATASET/images}"
GT="${GT:-$DATASET/instance_masks}"
MANIFEST="${MANIFEST:-$DATASET/manifest.csv}"
ZERO_SHOT="${ZERO_SHOT:-/raven/u/jiya/results/topometa/real_manual_zero_shot}"
RESULTS="${RESULTS:-/raven/u/jiya/results/topometa/real_manual_test72}"
CANDIDATES="${CANDIDATES:-$RESULTS/candidates}"
REPROMPT="${REPROMPT:-$RESULTS/reprompt_box56_raw}"
AUDITED="${AUDITED:-$RESULTS/auditor_03}"
MODEL="${MODEL:-/raven/u/jiya/results/topometa/repair_auditor.json}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
WORKERS="${WORKERS:-4}"
SAMPLE_LIST="$RESULTS/test_samples.txt"

mkdir -p "$RESULTS/logs" "$CANDIDATES" "$REPROMPT" "$AUDITED"
python3 - "$MANIFEST" "$SAMPLE_LIST" <<'PY'
import csv, sys
manifest, output = sys.argv[1:]
with open(manifest, newline='', encoding='utf-8') as handle:
    samples = [row['sample_id'] for row in csv.DictReader(handle) if row['split'] == 'test']
if len(samples) != 72:
    raise SystemExit(f'expected 72 test samples, found {len(samples)}')
with open(output, 'w', encoding='utf-8') as handle:
    handle.write('\n'.join(samples) + '\n')
PY

TOTAL="$(wc -l < "$SAMPLE_LIST")"
CHUNK="$(( (TOTAL + WORKERS - 1) / WORKERS ))"
REPROMPT_JOB="$(sbatch --parsable --partition=gpu1 \
  --array="0-$((WORKERS - 1))%$WORKERS" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
  --job-name=rgtest-reprompt --output="$RESULTS/logs/%x-%A_%a.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
START=\$((SLURM_ARRAY_TASK_ID * $CHUNK))
python "$TOPOMETA_ROOT/scripts/generate_candidates.py" \
  --images "$IMAGES" --image-glob '*.jpg' --predictions "$ZERO_SHOT" \
  --output "$CANDIDATES" --manifest "$RESULTS/candidates_\${SLURM_ARRAY_TASK_ID}.csv" \
  --sample-list "$SAMPLE_LIST" --start "\$START" --limit "$CHUNK" \
  --min-distance 20 --min-height 3 --smoothing-sigma 2 --skip-existing
python "$TOPOMETA_ROOT/scripts/realistic_reprompt.py" \
  --images "$IMAGES" --image-glob '*.jpg' --candidates "$CANDIDATES" \
  --config "$CONFIG" --checkpoint "$CHECKPOINT" --output "$REPROMPT" \
  --box-size 56 --sample-list "$SAMPLE_LIST" --start "\$START" --limit "$CHUNK" \
  --keep-all-components --skip-existing
EOF
)"

EVAL_JOB="$(sbatch --parsable --dependency="afterok:$REPROMPT_JOB" --partition=gpu1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:30:00 \
  --job-name=rgtest-eval --output="$RESULTS/logs/%x-%j.out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/repair_auditor.py" apply \
  --images "$IMAGES" --candidates "$CANDIDATES" --reprompt "$REPROMPT" \
  --sample-list "$SAMPLE_LIST" --model "$MODEL" --output "$AUDITED" --threshold 0.3
for STAGE in zero_shot candidates reprompt auditor; do
  case "\$STAGE" in
    zero_shot) PRED="$ZERO_SHOT" ;;
    candidates) PRED="$CANDIDATES" ;;
    reprompt) PRED="$REPROMPT" ;;
    auditor) PRED="$AUDITED" ;;
  esac
  python "$TOPOMETA_ROOT/scripts/evaluate_instances.py" \
    --gt "$GT" --pred "\$PRED" --sample-list "$SAMPLE_LIST" \
    --output "$RESULTS/\${STAGE}_instance_metrics.csv"
  python "$TOPOMETA_ROOT/scripts/evaluate_metrology.py" \
    --gt "$GT" --pred "\$PRED" --sample-list "$SAMPLE_LIST" \
    --output "$RESULTS/\${STAGE}_metrology_metrics.csv"
done
EOF
)"

printf 'test_samples=%s\nreprompt_array_job=%s\nevaluation_job=%s\n' "$TOTAL" "$REPROMPT_JOB" "$EVAL_JOB"
