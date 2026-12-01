#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

UPDATES=${UPDATES:-3000}
if [[ ! "$UPDATES" =~ ^[1-9][0-9]*$ ]]; then
    echo "UPDATES must be a positive integer" >&2
    exit 2
fi

device="${DEVICE:-cuda}"
common=(--updates "$UPDATES" --seed 42 --device "$device" --no-auto-resume)
milestones=()
for update in 1000 2000 3000; do
    if (( update < UPDATES )); then
        milestones+=("$update")
    fi
done
milestones+=("$UPDATES")

checkpoints=()
for mode in mix_rev emagnet_rev; do
    case "$mode" in
        mix_rev) settings=(--set magnet_spans=0.5,0.75,0.9) ;;
        emagnet_rev) settings=(--set magnet_ema=0.9997) ;;
    esac
    out="runs/ab-${mode//_/-}"
    ./scripts/run_1v1.sh "${common[@]}" --out "$out" --magnet-mode "$mode" "${settings[@]}"
    for update in "${milestones[@]}"; do
        printf -v snapshot '%s/snapshots/policy-%05d.pt' "$out" "$update"
        if [[ ! -f "$snapshot" ]]; then
            echo "Missing A/B snapshot $snapshot" >&2
            exit 1
        fi
        checkpoints+=("$snapshot")
    done
done

for snapshot in runs/aatrox-1v1-v5/snapshots/policy-{02000,03500}.pt; do
    if [[ -f "$snapshot" ]]; then
        checkpoints+=("$snapshot")
    fi
done

exec ./scripts/tournament.sh "${checkpoints[@]}" --champions aatrox --bots all --device "$device" --out runs/ab-tournament
