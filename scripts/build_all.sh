#!/usr/bin/env bash
# Rebuild every derived product of an ingested store, stage by stage. Stops at the first
# failure; each stage's full output is in out/run/<stage>.log.
#
#   bash scripts/build_all.sh [--epochs N]
set -euo pipefail

EPOCHS=20
if [[ "${1:-}" == "--epochs" ]]; then EPOCHS="$2"; fi

LOG=out/run
mkdir -p "$LOG"

stage() {
    local name="$1"; shift
    local t0=$SECONDS
    echo "=== $name  [$(date +%H:%M:%S)]"
    if ! "$@" > "$LOG/$name.log" 2>&1; then
        echo "FAILED: $name (see $LOG/$name.log)"; tail -20 "$LOG/$name.log"; exit 1
    fi
    grep -v -e FITSFixedWarning -e "^  epoch" -e "covered$" "$LOG/$name.log" | tail -3
    echo "    ($((SECONDS - t0)) s)"
}

stage concentration uv run roman-concentration
stage pca-embed     uv run roman-embed
stage pca-index     uv run roman-index --model pca64-H158-ba0.8
stage cnn-train     uv run roman-train --epochs "$EPOCHS"
stage cnn-index     uv run roman-index --model cnn256-H158
stage debias        uv run roman-debias --model cnn256-H158 --iterations 3
stage debias-index  uv run roman-index --model cnn256-H158-nosnr3
stage timedomain    uv run roman-timedomain
stage events        uv run roman-events
echo "=== done  [$(date +%H:%M:%S)]"
