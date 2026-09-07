#!/usr/bin/env bash
# Source this file on Raven2 before installing/running SAM2.
set -euo pipefail
module load anaconda/3/2023.03
module load cuda/12.1
export SAM2_REPO="${SAM2_REPO:-/raven/u/jiya/sam2}"
export TOPOMETA_ROOT="${TOPOMETA_ROOT:-/raven/u/jiya/TopoMeta-SAM2}"
export CUDA_HOME="${CUDA_HOME:-/mpcdf/soft/SLE_15/packages/x86_64/cuda/12.1.1}"
export PYTHONPATH="$TOPOMETA_ROOT:$SAM2_REPO${PYTHONPATH:+:$PYTHONPATH}"
