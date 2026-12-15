#!/usr/bin/env bash
# Rebuild every result from the raw data, in order, without any tuning.
#
#   ./run_all.sh                  everything, including the downloads
#   ./run_all.sh --skip-extract   start from the files already in data/raw/
#
# The model settings come from results/final_config.json (frozen) and the tree
# settings from results/trees_tuning.csv. Stops at the first error.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

SKIP_EXTRACT=0
for arg in "$@"; do
  case "$arg" in
    --skip-extract) SKIP_EXTRACT=1 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

step() {  # step "<name>" "<expected time>" command...
  local name=$1 estimate=$2; shift 2
  echo
  echo "=== $name (expected: $estimate)"
  local start=$SECONDS
  "$@"
  echo "--- $name done in $((SECONDS - start)) s"
}

if [ "$SKIP_EXTRACT" -eq 0 ]; then
  step "1a. extract 2022 from FastF1" "about 5 min first time; seconds if data/raw exists" $PY -m src.extract
  step "1b. extract 2023-2024 from OpenF1" "about 15 min first time (throttled); seconds from cache/" \
       $PY -m src.extract_openf1
  step "1c. check the track status mapping" "about 25 s" $PY -m src.check_track_status
else
  echo "skipping extraction: using data/raw/"
  ls data/raw/*_meta.json > /dev/null  # fails if there is no raw data
fi
step "2. data consistency report" "a few seconds" $PY -m src.data_report
step "3. preprocess" "a few seconds" $PY -m src.preprocess
step "4. samples and skipped stages" "a few seconds" $PY -m src.dataset
step "5. baselines (fit on 2022, trees chosen on 2023)" "about 25 s" $PY -m src.baselines
step "6. train A-D with the frozen settings, 3 seeds each" "about 4 min" \
     $PY -m src.ablations --include-a
step "7. check: reproduce the saved 2023 numbers" "about 25 s" $PY -m src.evaluate --check
step "8. 2024 test, tables and RQ figures" "about 35 s" $PY -m src.evaluate
step "9. error analysis" "about 35 s" $PY -m src.error_analysis
step "10. tests" "about 30 s" $PY -m pytest -q
echo
echo "All steps finished in $SECONDS s."
