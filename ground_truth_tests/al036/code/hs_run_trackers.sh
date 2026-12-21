#!/bin/bash
# AL036: 4 shanks, so the pyDANT per-shank stage runs for shanks 0-3 (as AL032).
# The 5 methods on the re-sorted halves, per day: UnitMatch (plain), UnitMatch + SLT, pyDANT (plain, seed 1234),
# pyDANT + SLT (seed 1234), ours (fit on h1, predict h2). Inputs from code/hs_tracker_inputs.py.
# Idempotent per method (skips a method whose output exists).
# usage: bash code/hs_run_trackers.sh <day> [...]     (NJ = pyDANT n_jobs, default 2)
set -uo pipefail
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
TR=$HS/trackers
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
PYD=/scratch/tjv235/conda_backup/.conda/envs/pydant/bin/python
DST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code
NJ=${NJ:-2}
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
mkdir -p "$TR/logs"
dant() {  # $1 = arm (plain|slt), $2 = day
  local S=$TR/dant_settings/plain.json; [[ $1 == slt ]] && S=$TR/dant_settings/slt_$2.json
  local OUT=$TR/runs/dant_$1/$2; mkdir -p "$OUT"
  [[ -f $OUT/IdxCluster.npy ]] && { echo "  pyDANT $1 exists"; return; }
  ( cd "$DST" && \
    $PYD "$HS/code/rl_dant_stage.py" --stage prep --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 && \
    for K in 0 1 2 3; do $PYD "$HS/code/rl_dant_stage.py" --stage shank --shank $K --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 || exit 1; done && \
    $PYD "$HS/code/rl_dant_stage.py" --stage merge --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 \
  ) > "$TR/logs/dant_$1_$2.log" 2>&1 || echo "  pyDANT $1 FAILED for $2 (logs/dant_$1_$2.log)"
}
for DAY in "$@"; do
  echo "== $DAY $(date +%T)"
  for MODE in none add; do
    [[ -f $TR/runs/um_$MODE/$DAY/MatchProb.npy ]] && continue
    $PY "$HS/code/hs_um.py" "$DAY" --mode $MODE > "$TR/logs/um_${MODE}_$DAY.log" 2>&1 || echo "  UnitMatch $MODE FAILED for $DAY"
  done
  dant plain "$DAY"
  dant slt "$DAY"
  [[ -f $TR/runs/ours/$DAY.csv ]] || \
    $PY "$HS/code/hs_ours.py" "$DAY" > "$TR/logs/ours_$DAY.log" 2>&1 || echo "  ours FAILED for $DAY"
  echo "== $DAY done $(date +%T)"
done
