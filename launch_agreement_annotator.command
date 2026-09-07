#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PROJECT_ROOT/.venv-annotation/bin/python"
PACKAGE="$PROJECT_ROOT/annotation/exone_real_benchmark_42"
ANNOTATOR="${1:-second-annotator}"
if [[ ! -x "$PYTHON" ]]; then
  printf 'Annotation environment missing. Install requirements-annotation.txt first.\n'
  exit 1
fi
cd "$PROJECT_ROOT"
exec "$PYTHON" scripts/napari_annotator.py \
  --package "$PACKAGE" --annotator "$ANNOTATOR" --agreement-mode
