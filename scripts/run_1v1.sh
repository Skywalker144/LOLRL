#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p .deps/mpl .deps/inductor
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.deps/mpl}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PWD/.deps/inductor}"

conda_bin="${LOLRL_CONDA:-/home/sky/miniconda3/bin/conda}"
# Conda's CUDA activation hooks may read optional unset variables.
set +u
eval "$("$conda_bin" shell.bash hook)"
conda activate pytorch
set -u
python -m ataraxos.build

roster=(--champions aatrox)
for argument in "$@"; do
    case "$argument" in
        --champions|--champions=*|--spec|--spec=*) roster=(); break ;;
    esac
done

# Replace the launcher so Ctrl+C reaches the process that owns the checkpoint.
exec python -m ataraxos "${roster[@]}" --out runs/aatrox-1v1-v4 --updates 0 --auto-resume \
    --envs 512 --algo ripo_factored --magnet-mode emagnet_fwd --privileged-critic --pfsp \
    --set width=256 --set layers=2 --set entity_dim=128 --set critic_width=256 --set anneal=1500 --set lr_floor=0.1 \
    --set historical=0.2 --set snapshot_every=50 --set pool_size=6 --set archive_size=0 \
    --set timeout_value=0.0 --set kill_time_bonus=0.1 \
    --eval-pairs 24 --eval-every 50 --save-every 25 --plot-every 25 --replay-every 75 "$@"
