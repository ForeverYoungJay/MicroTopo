#!/usr/bin/env bash
set -euo pipefail

: "${SAM2_REPO:?Set SAM2_REPO to the official facebookresearch/sam2 checkout}"
: "${SAM2_CONFIG:?Set SAM2_CONFIG to a SAM2 training config}"

cd "$SAM2_REPO"
python -m torch.distributed.run --nproc_per_node="${NPROC_PER_NODE:-1}" \
  training/train.py -c "$SAM2_CONFIG" "${@}"
