#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi/IMG/IMG}"
CHECKPOINT="${CHECKPOINT:-/raven/u/jiya/checkpoints/sam2.1_hiera_base_plus.pt}"
CONFIG="${CONFIG:-$SAM2_REPO/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml}"
OUT="${OUT:-/raven/u/jiya/results/topometa/voronoi_zero_shot}"
mkdir -p "$OUT/logs"
sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=topometa-synzero
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=$OUT/logs/%x-%j.out
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/batch_auto_segment.py" \\
  --input "$DATA_ROOT" \\
  --config "$CONFIG" \\
  --checkpoint "$CHECKPOINT" \\
  --output "$OUT" \\
  --points-per-side "${POINTS_PER_SIDE:-24}"
EOF
