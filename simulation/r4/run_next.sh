#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
test -f logs/prep_time.json
if [ ! -f logs/selection_time.json ]; then
 python3 select_r4.py >> logs/selection.log 2>&1
fi
python3 production.py "${1:-131072}" >> logs/production.log 2>&1
