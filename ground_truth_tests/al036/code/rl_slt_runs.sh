#!/bin/bash
# AL036: 4 shanks, so the pyDANT per-shank stage runs for shanks 0-3 (as AL032).
# Relabelled test, SLT arms (+ UnitMatch plain through the same runner, as a check against the shankfix run).
set -uo pipefail
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT; RL=$HS/relabel
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
PYD=/scratch/tjv235/conda_backup/.conda/envs/pydant/bin/python
DST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
for DAY in "$@"; do
  echo "== $DAY $(date +%T)"
  for MODE in none add; do
    $PY "$HS/code/hs_um.py" "$DAY" --mode $MODE --root "$RL" > "$RL/logs/um2_${MODE}_$DAY.log" 2>&1 || echo "  UM $MODE FAILED $DAY"
  done
  OUT=$RL/runs/dant_slt/$DAY; mkdir -p "$OUT"; S=$RL/dant_settings/slt_$DAY.json
  [[ -f $OUT/IdxCluster.npy ]] || ( cd "$DST" && \
    $PYD "$HS/code/rl_dant_stage.py" --stage prep --settings "$S" --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234 && \
    for K in 0 1 2 3; do $PYD "$HS/code/rl_dant_stage.py" --stage shank --shank $K --settings "$S" --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234 || exit 1; done && \
    $PYD "$HS/code/rl_dant_stage.py" --stage merge --settings "$S" --data "$RL/dant_input/$DAY" --out "$OUT" --n-jobs 2 --seed 1234 \
  ) > "$RL/logs/dant_slt_$DAY.log" 2>&1 || echo "  pyDANT SLT FAILED $DAY"
done
echo "ALL DONE $(date +%T)"
