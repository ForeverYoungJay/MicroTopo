#!/usr/bin/env bash
# Submit only a short dependency/GPU check; it does not access the dataset.
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
mkdir -p "$TOPOMETA_ROOT/logs"
sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=topometa-smoke
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --output=$TOPOMETA_ROOT/logs/smoke-%j.out
set -euo pipefail
source "$TOPOMETA_ROOT/scripts/raven_env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
python - <<'PY'
import torch
from sam2.build_sam import build_sam2
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("sam2 import ok")
PY
EOF
