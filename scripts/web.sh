#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
conda="${LOLRL_CONDA:-/home/sky/miniconda3/bin/conda}"
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
if ! "$conda" run --no-capture-output -n pytorch python -c 'import aiohttp' >/dev/null 2>&1; then
    printf '%s\n' '缺少本地 aiohttp，启动前请按 README 安装 web/requirements.txt。' >&2
    exit 1
fi
./scripts/build.sh
exec "$conda" run --no-capture-output -n pytorch python -m web.server --host "${HOST:-127.0.0.1}" "$@"
