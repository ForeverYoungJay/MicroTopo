#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
DATA_ROOT="${DATA_ROOT:-/raven/u/jiya/datasets/voronoi}"
OUT="${OUT:-/raven/u/jiya/datasets/voronoi_instance_gt}"
mkdir -p "$OUT/logs"
sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=topometa-gt
#SBATCH --partition=small
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=$OUT/logs/%x-%j.out
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python "$TOPOMETA_ROOT/scripts/prepare_instance_gt.py" \\
  --images "$DATA_ROOT/IMG/IMG" \\
  --masks "$DATA_ROOT/MASK/MASK" \\
  --output "$OUT" \\
  --count 800 \\
  --source synthetic_boundary \\
  --threshold 128 \\
  --erosion-radius 1 \\
  --min-size 200
EOF
