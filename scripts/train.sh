#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p .deps/mpl .deps/inductor
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.deps/mpl}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PWD/.deps/inductor}"
./scripts/build.sh
exec "${LOLRL_CONDA:-/home/sky/miniconda3/bin/conda}" run --no-capture-output -n pytorch python -m ataraxos "$@"
