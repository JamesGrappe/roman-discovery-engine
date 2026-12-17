#!/usr/bin/env bash
# Program 1055 (M13), field 0, WFI14 (centred on the cluster core) in F146: 740 images in
# 17 h at a 1.4-min cadence, one roll. Template from every 8th image (93, kept on disk), then
# the season pass streams all 740 (153 GB) without keeping them.
# Resume from a stage: bash scripts/run_1055.sh freeze   (earlier stages are skipped)
set -euo pipefail
T=store-mast-1055-wfi14-F146-every8
S=store-mast-1055-wfi14-F146
RAW=data/raw-1055
WORK=data/work-1055
LOG=out/run/1055
mkdir -p "$LOG"
export PYTHONUNBUFFERED=1
FROM=${1:-fetch}
STARTED=0
run() { local name=$1; shift; [ "$name" = "$FROM" ] && STARTED=1; [ $STARTED = 1 ] || { echo "== skip $name"; return; }; echo "== $name $(date +%T)"; uv run "$@" > "$LOG/$name.log" 2>&1; tail -n 3 "$LOG/$name.log"; }

run fetch roman-fetch --store $T --raw-dir $RAW
run align roman-align --store $T --band F146 --raw-dir $RAW
run refdiff roman-refdiff --store $T --band F146 --raw-dir $RAW --work-dir $WORK --template 93 --min-images 4 --detector tiles --device auto
run positions roman-forcedvar --store $T --band F146 --make-positions --all-stars --tag=-all
run freeze roman-season freeze --store $T --band F146 --work-dir $WORK --positions forced-positions-F146-all
run season roman-season run --store $S --band F146 --work-dir $WORK --raw-dir $RAW --device auto
run merge roman-season merge --store $S --band F146 --work-dir $WORK --tag=-season
run forcedvar roman-forcedvar --store $S --band F146 --tag=-season --source refdiff --plots out/forcedvar-1055-wfi14
echo "== done $(date +%T)"
