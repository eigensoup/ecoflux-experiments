#!/usr/bin/env bash
# Overnight launcher: waits for tonight-20261202 (bbs-distinct) to finish and for 23:00, then runs
# queues/paper1-20261202.sh and queues/paper1b-20261202.sh in turn, one job at a time.
#
#   nohup caffeinate -is queues/overnight-20261202.sh > ~/Data/ecoflux-data/runs/overnight-20261202.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)
until grep -q "queue done" "$RUNS/tonight-20261202.log" 2>/dev/null; do sleep 300; done
until [ "$(date +%H%M)" -ge 2300 ] || [ "$(date +%H)" -lt 12 ]; do sleep 300; done
echo "$(date '+%F %T') overnight start"
queues/paper1-20261202.sh > "$RUNS/paper1-20261202.log" 2>&1
queues/paper1b-20261202.sh > "$RUNS/paper1b-20261202.log" 2>&1
echo "$(date '+%F %T') overnight done"
