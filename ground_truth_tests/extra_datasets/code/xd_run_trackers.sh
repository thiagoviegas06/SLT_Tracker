#!/bin/bash
# UnitMatch (plain) and pyDANT (plain, seed 1234) on the extra datasets' part pairs. Inputs: code/xd_inputs.py.
# Same calls as HalfSession_GT/code/hs_run_trackers.sh (pyDANT through rl_dant_stage.py, shanks read from the data).
# Idempotent per method. usage: bash code/xd_run_trackers.sh <rec> [...]   (NJ = pyDANT n_jobs, default 2)
# Relabelled test: TR=$XD/relabel/trackers bash code/xd_run_trackers.sh <rec> [...]
# SLT arms: UM_MODES="none add" DANT_ARMS="plain slt" bash code/xd_run_trackers.sh <rec> [...]
set -uo pipefail
XD=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT
TR=${TR:-$XD/trackers}
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
PYD=/scratch/tjv235/conda_backup/.conda/envs/pydant/bin/python
DST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code
PLAIN=$HS/trackers/dant_settings/plain.json
UM_MODES=${UM_MODES:-none}       # "none add" adds UnitMatch + SLT (needs code/xd_slt_inputs.py)
DANT_ARMS=${DANT_ARMS:-plain}     # "plain slt" adds pyDANT + SLT
NJ=${NJ:-2}
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
mkdir -p "$TR/logs"
dant() {  # $1 = arm (plain|slt), $2 = recording
  local S=$PLAIN; [[ $1 == slt ]] && S=$TR/dant_settings/slt_$2.json
  local OUT=$TR/runs/dant_$1/$2; mkdir -p "$OUT"
  [[ -f $OUT/IdxCluster.npy ]] && return
  ( cd "$DST" && \
    $PYD "$HS/code/rl_dant_stage.py" --stage prep --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 && \
    for K in $($PY -c "import numpy as np; print(*np.unique(np.load('$OUT/unit_shanks.npy')).astype(int))"); do
      $PYD "$HS/code/rl_dant_stage.py" --stage shank --shank $K --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 || exit 1; done && \
    $PYD "$HS/code/rl_dant_stage.py" --stage merge --settings "$S" --data "$TR/dant_input/$2" --out "$OUT" --n-jobs $NJ --seed 1234 \
  ) > "$TR/logs/dant_$1_$2.log" 2>&1 || echo "  pyDANT $1 FAILED for $2 (logs/dant_$1_$2.log)"
}
for R in "$@"; do
  echo "== $R $(date +%T)"
  for MODE in $UM_MODES; do
    [[ -f $TR/runs/um_$MODE/$R/MatchProb.npy ]] || \
      $PY "$XD/code/xd_um.py" "$R" --mode $MODE --root "$TR" > "$TR/logs/um_${MODE}_$R.log" 2>&1 || echo "  UnitMatch $MODE FAILED for $R"
  done
  for ARM in $DANT_ARMS; do dant $ARM "$R"; done
  echo "== $R done $(date +%T)"
done
