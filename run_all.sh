#!/usr/bin/env bash
# Full pipeline, from raw downloads to submission CSV. Usage: bash run_all.sh <python> <out.csv>
# Optional: ZVN_CACHE=<dir> to write all intermediate files to another cache folder.
set -euo pipefail
PY=${1:-.venv/Scripts/python}; OUT=${2:-submission.csv}
cd "$(dirname "$0")/src"
$PY -I build_sa_cache.py
$PY -I wav_to_bands.py
$PY -I make_dataset.py 200000 20261018 sim_train
[ "${SKIP_CV:-0}" = 1 ] || $PY -I train_cv.py sim_train   # leave-one-site-out report (not needed for the CSV)
$PY -I train_final.py sim_train
$PY -I predict.py "$OUT"
