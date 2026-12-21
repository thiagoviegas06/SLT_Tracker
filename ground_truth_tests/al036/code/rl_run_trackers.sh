#!/bin/bash
# AL036: 4 shanks, so the pyDANT per-shank stage runs for shanks 0-3 (as AL032).
# Relabelled test, step 3: UnitMatch (no SLT) and pyDANT (Waveform + AutoCorr, seed 1234) on h1 / h2 of each day,
# as two separate sessions. Waits for rl_prepare.py's waveforms first.
# usage: bash code/rl_run_trackers.sh 2020-02-14 2020-02-20
set -euo pipefail
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
RL=$HS/relabel
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
PYD=/scratch/tjv235/conda_backup/.conda/envs/pydant/bin/python
UMR=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/unitmatch_shankfix/code/run_unitmatch_al032_shankfix.py
DST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for DAY in "$@"; do
  S=AL032_$DAY
  until [ -f "$RL/runs/$S/orig_h2/_WAVEFORMS_SUCCESS" ]; do sleep 30; done
  echo "== $DAY inputs $(date)"
  $PY "$HS/code/rl_build_inputs.py" "$DAY"
  echo "== $DAY UnitMatch $(date)"
  $PY "$UMR" --base "$RL/um_input" --days "${DAY}h1" "${DAY}h2" --out "$RL/um_runs/$DAY" > "$RL/logs/um_$DAY.log" 2>&1 \
    || echo "UnitMatch FAILED for $DAY (see logs/um_$DAY.log)"
  echo "== $DAY pyDANT $(date)"
  OUT=$RL/dant_runs/$DAY; mkdir -p "$OUT"
  ( cd "$DST" && \
    $PYD /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/rl_dant_stage.py --stage prep --settings settings_al032.json --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234 && \
    for K in 0 1 2 3; do $PYD /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/rl_dant_stage.py --stage shank --shank $K --settings settings_al032.json --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234; done && \
    $PYD /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/rl_dant_stage.py --stage merge --settings settings_al032.json --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234 \
  ) > "$RL/logs/dant_$DAY.log" 2>&1 || echo "pyDANT stage failed for $DAY (see logs/dant_$DAY.log; IdxCluster may still exist)"
  echo "== $DAY done $(date)"
done
