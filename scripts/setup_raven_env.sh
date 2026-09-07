#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/raven_env.sh"
ENV_PREFIX="${ENV_PREFIX:-/raven/u/jiya/conda-envs/topometa-sam2}"
if [ ! -d "$ENV_PREFIX" ]; then
  conda create -y -p "$ENV_PREFIX" python=3.10
fi
conda run -p "$ENV_PREFIX" python -m pip install --upgrade pip
conda run -p "$ENV_PREFIX" python -m pip install \
  torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
conda run -p "$ENV_PREFIX" python -m pip install -e "$SAM2_REPO"
conda run -p "$ENV_PREFIX" python -m pip install -r "$TOPOMETA_ROOT/requirements-gpu.txt"
echo "Environment ready: $ENV_PREFIX"
echo "Activate with: conda activate $ENV_PREFIX"
