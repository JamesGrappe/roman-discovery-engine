#!/usr/bin/env bash
# Real-data chain on program 1018 (LMC crowded field), WFI01 F146, every 4th image, with the
# images already on disk (roman-fetch --store store-mast-1018-wfi01-F146-every4 --raw-dir data/raw-1018).
set -euo pipefail
S=store-mast-1018-wfi01-F146-every4
RAW=data/raw-1018
WORK=data/work-1018
LOG=out/run/1018
mkdir -p "$LOG"
export PYTHONUNBUFFERED=1  # progress lines reach the logs as they happen
# Resume from a stage: bash scripts/run_1018.sh positions   (earlier stages are skipped)
FROM=${1:-align}
STARTED=0
run() { local name=$1; shift; [ "$name" = "$FROM" ] && STARTED=1; [ $STARTED = 1 ] || { echo "== skip $name"; return; }; echo "== $name $(date +%T)"; uv run "$@" > "$LOG/$name.log" 2>&1; tail -n 3 "$LOG/$name.log"; }

run align roman-align --store $S --band F146 --raw-dir $RAW
run refdiff roman-refdiff --store $S --band F146 --raw-dir $RAW --work-dir $WORK --template 216 --min-images 4
run positions roman-forcedvar --store $S --band F146 --make-positions --all-stars --tag=-all
run scenediff roman-scenediff --store $S --band F146 --raw-dir $RAW --candidates forced-positions-F146-all --tag=-all --chunk 6000 --workers 4 --measure-workers 14
run blockref roman-blockref --store $S --band F146 --raw-dir $RAW --work-dir $WORK --positions forced-positions-F146-all --tag=-all
run forcedvar roman-forcedvar --store $S --band F146 --source scene --tag=-all --block-ref --plots out/forcedvar-1018-wfi01-all
echo "== done $(date +%T)"
