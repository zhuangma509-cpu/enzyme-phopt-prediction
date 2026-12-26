#!/usr/bin/env bash
# Run at project root after dependencies and official weight download.
set -euo pipefail
export MPLCONFIGDIR="$PWD/work/env/mpl"
export CUDA_CACHE_PATH="$PWD/work/env/cuda"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -u work/esm/extract.py "$@" 2>&1 | tee -a work/esm/extraction.log
