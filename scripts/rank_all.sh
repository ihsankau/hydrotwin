#!/bin/bash
# Rank several AHN sheets one after another. Sheets already finished are skipped,
# and finished OSM parts are reused, so you can simply run this again after a stop.
cd /path/to/tier1_hydro_twin
source /app/utils/anaconda3-2024.02/etc/profile.d/conda.sh
conda activate hydrotwin
export PYTHONPATH=/path/to/tier1_hydro_twin/src:$PYTHONPATH
SHEETS="${*:-38DN1 38EN2 38GN2 31DN2 10EN2 03DZ2 65HN1}"
for S in $SHEETS; do
  if grep -q "tiles with culverts" logs/rank_$S.txt 2>/dev/null; then echo "=== $S already done"; continue; fi
  for TRY in 1 2 3; do
    echo "=== $S (try $TRY) $(date +%H:%M)"
    python -u scripts/rank_subtiles.py --sheets $S --top 4 > logs/rank_$S.txt 2>&1 && break
    echo "$S failed, waiting 3 min"; sleep 180
  done
done
echo "ALL DONE $(date +%H:%M)"
