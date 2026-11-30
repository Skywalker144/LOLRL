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

roster=(--champions all)
for argument in "$@"; do
    case "$argument" in
        --champions|--champions=*|--spec|--spec=*) roster=(); break ;;
    esac
done

# Replace the launcher so Ctrl+C reaches the process that owns the checkpoint.
exec python -m ataraxos "${roster[@]}" --out runs/all-champions-v5 --updates 0 --auto-resume \
    --envs 512 --algo ripo_factored --magnet-mode window_rev --privileged-critic --pfsp \
    --set width=256 --set layers=2 --set entity_dim=128 --set critic_width=256 --set anneal=5000 --set lr_floor=0.2 \
    --set alpha=0.03 --set alpha_dir=0.006 --set alpha_dist=0.008 --set alpha_tail=0.001 \
    --set magnet_weight=0.03 --set magnet_warmup=50 --set magnet_window=3 --set magnet_interval=50 --set entropy_floor=0.003 \
    --set archive_every=200 --set archive_size=20 \
    --eval-pairs 26 --eval-every 100 --save-every 50 --plot-every 25 --replay-every 200 "$@"
