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
exec python -m ataraxos "${roster[@]}" --out runs/aatrox-1v1-v6 --updates 0 --auto-resume \
    --envs 512 --algo ripo_factored --magnet-mode mix_rev --privileged-critic --pfsp \
    --set width=256 --set layers=2 --set entity_dim=128 --set critic_width=256 \
    --set alpha=0.03 --set alpha_dir=0.006 --set alpha_dist=0.008 --set alpha_tail=0.001 \
    --set magnet_weight=0.03 --set magnet_warmup=50 --set magnet_spans=0.5,0.75,0.9 \
    --set entropy_floor=0.0 --set entropy_barrier=0.5 --set target_ent_cmd=0.22 --set target_ent_move=0.45 \
    --set target_ent_skill=0.15 --set target_ent_dist=0.15 \
    --set anneal=4000 --set lr_floor=0.25 --set kl_target_low=0.002 --set kl_target_high=0.012 --set lr_scale_max=1.2 \
    --set historical=0.40 --set snapshot_every=50 --set pool_size=6 --set archive_every=100 --set archive_size=64 \
    --set active_opponents=6 \
    --set timeout_value=0.0 --set kill_time_bonus=0.05 \
    --eval-pairs 24 --eval-every 50 --save-every 25 --plot-every 25 --replay-every 75 "$@"
