#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${LOLRL_CONDA:-/home/sky/miniconda3/bin/conda}" run --no-capture-output -n pytorch python scripts/fetch_lol_assets.py "$@"
