#!/bin/bash
# AL036 relabelled test, the baseline trackers on one day (h1 / h2 of the original units as two sessions):
#   UnitMatch +/- SLT (hs_um.py --root relabel -> relabel/runs/um_none|um_add), pyDANT (-> relabel/dant_runs),
#   pyDANT + SLT (-> relabel/runs/dant_slt), DeepUnitMatch +/- SLT (held-out m6_2 -> dum6_*, shipped -> dum_*).
# Needs code/rl_prep_all.sh first. Every step skips outputs that exist.
# usage: bash code/rl_run_day.sh <day> [...]      (NJ = pyDANT n_jobs, default 2)
set -uo pipefail
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT; RL=$HS/relabel
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
PYD=/scratch/tjv235/conda_backup/.conda/envs/pydant/bin/python
DST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code
NJ=${NJ:-2}
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
mkdir -p "$RL/logs"
dant() {  # $1 = settings json, $2 = output dir, $3 = day, $4 = log tag
  mkdir -p "$2"
  [[ -f $2/IdxCluster.npy ]] && { echo "  pyDANT $4 exists"; return; }
  ( cd "$DST" && \
    $PYD "$HS/code/rl_dant_stage.py" --stage prep --settings "$1" --data "$RL/dant_input/$3" --out "$2" --n-jobs $NJ --seed 1234 && \
    for K in 0 1 2 3; do $PYD "$HS/code/rl_dant_stage.py" --stage shank --shank $K --settings "$1" --data "$RL/dant_input/$3" --out "$2" --n-jobs $NJ --seed 1234 || exit 1; done && \
    $PYD "$HS/code/rl_dant_stage.py" --stage merge --settings "$1" --data "$RL/dant_input/$3" --out "$2" --n-jobs $NJ --seed 1234 \
  ) > "$RL/logs/dant_$4_$3.log" 2>&1 || echo "  pyDANT $4 FAILED for $3 (relabel/logs/dant_$4_$3.log)"
}
for DAY in "$@"; do
  echo "== $DAY $(date +%T)"
  for MODE in none add; do
    [[ -f $RL/runs/um_$MODE/$DAY/MatchProb.npy ]] && continue
    $PY "$HS/code/hs_um.py" "$DAY" --mode $MODE --root "$RL" > "$RL/logs/um_${MODE}_$DAY.log" 2>&1 || echo "  UnitMatch $MODE FAILED for $DAY"
  done
  dant "$HS/trackers/dant_settings/plain.json" "$RL/dant_runs/$DAY" "$DAY" plain
  dant "$RL/dant_settings/slt_$DAY.json" "$RL/runs/dant_slt/$DAY" "$DAY" slt
  ( cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/DeepUnitMatch_GT/code && \
    for CK in m6_2 default; do $PY dum_run.py --test a36_relabel --ckpt $CK "$DAY" 2>&1 | grep -E "^\[dum\]|Error|FAILED" | cut -c1-200 || true; done )
  echo "== $DAY done $(date +%T)"
done
