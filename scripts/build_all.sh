#!/usr/bin/env bash
# Rebuild every derived product of an ingested store, stage by stage. Stops at the first
# failure; each stage's full output is in out/run/<stage>.log.
#
#   bash scripts/build_all.sh [--epochs N] [--stages "pca-index cnn-train ..."]
set -euo pipefail

EPOCHS=20
STAGES="concentration pca-embed pca-index cnn-train cnn-index debias debias-index inv-train inv-index colours colour-sim colour-sim-index colour-anom colour-anom-index lightcurves timedomain events web"
# Optional, not in the default list: widestamps x2-train x2-index diffphot.
# Every stage that reads raw images needs ingest --keep-raw.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs) EPOCHS="$2"; shift 2 ;;
        --stages) STAGES="$2"; shift 2 ;;
        *) echo "unknown argument: $1"; exit 2 ;;
    esac
done

LOG=out/run
mkdir -p "$LOG"

stage() {
    local name="$1"; shift
    [[ " $STAGES " == *" $name "* ]] || return 0
    local t0=$SECONDS
    echo "=== $name  [$(date +%H:%M:%S)]"
    # -u: unbuffered, so the stage log shows progress while it runs.
    if ! PYTHONUNBUFFERED=1 "$@" > "$LOG/$name.log" 2>&1; then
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
stage inv-train     uv run roman-train --epochs "$EPOCHS" --adv-weight 1 --p-depth-mismatch 0.5 --name cnn256-H158-inv
stage inv-index     uv run roman-index --model cnn256-H158-inv
stage widestamps    uv run roman-widestamps --scale 2
stage x2-train      uv run roman-train --epochs "$EPOCHS" --scales 1 2 --name cnn256-H158-x2
stage x2-index      uv run roman-index --model cnn256-H158-x2
stage colours       uv run roman-colours
stage colour-sim    uv run roman-combine --model cnn256-H158-nosnr3 --alpha 1
stage colour-sim-index uv run roman-index --model cnn256-H158-nosnr3-col1
stage colour-anom   uv run roman-combine --model cnn256-H158-inv --alpha 1
stage colour-anom-index uv run roman-index --model cnn256-H158-inv-col1
stage lightcurves   uv run roman-lightcurves --band H158
stage diffphot      uv run roman-diffphot --band H158
stage timedomain    uv run roman-timedomain
stage events        uv run roman-events
stage web           uv run roman-web
echo "=== done  [$(date +%H:%M:%S)]"
