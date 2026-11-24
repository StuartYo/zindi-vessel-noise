#!/usr/bin/env bash
# Clean report model, after src/report/cv_cross.py has chosen it (reports/clean_prereg.md).
# Usage: bash run_clean.sh <chosen config, e.g. c1a>
set -euo pipefail
C=$1; PY=${PY:-../.venv/Scripts/python}
cd "$(dirname "$0")/src"
$PY -I exp.py final "$C"
$PY -I exp.py predict "$C" "../reports/sub_${C}.csv"   # written, not uploaded
$PY -I report/sa_infer.py "$C"
$PY -I report/pressure_map.py "$C"
$PY -I report/rhythm.py "$C"
$PY -I report/evidence.py "$C"
$PY -I report/explain.py "$C"
for H in seed site1 rec7005 2023; do
  $PY -I exp.py build "${C}_ho_${H}"
  $PY -I exp.py final "${C}_ho_${H}"
done
$PY -I report/holdout_map.py "$C"
$PY -I report/eval_loso.py "$C"
$PY -I report/ablations.py "$C"
echo "CLEAN_DONE $C"
