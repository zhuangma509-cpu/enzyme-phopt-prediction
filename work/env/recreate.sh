#!/usr/bin/env bash
# Run from project root on Linux x86_64 with Python 3.12 and a CUDA-capable driver.
set -euo pipefail
export UV_CACHE_DIR="$PWD/work/env/cache"
if [[ ! -e .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python --torch-backend cu128 -r work/env/requirements.txt
uv pip check --python .venv/bin/python
if [[ ! -e work/esm/esm2_t30_150M_UR50D.pt ]]; then
    curl -fsSL --retry 3 -o work/esm/esm2_t30_150M_UR50D.pt https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt
fi
sha256sum -c work/esm/weights.sha256
