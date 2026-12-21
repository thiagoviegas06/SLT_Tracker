#!/bin/bash
# AL036 relabelled test, everything that is not per-day tracker work (2026-11-13, copied from AL031_GT):
#   1. relabel/runs/<session>/orig_h1, orig_h2 -> links to runs/<session>/orig_h* (the full-sort task already cut the
#      original units at the midpoint with the same code rl_prepare.py uses, so nothing is re-extracted)
#   2. tracker inputs (rl_build_inputs.py), SLT inputs + pyDANT SLT settings (rl_slt.py, all days in one call)
#   3. our tracker: original rules (rl_ours.py, all days in one process: shared random stream), then the no-range,
#      DREDge and fragment-aware versions (al_frag.py --relabel, same day order; DREDge from runs/motion)
# usage: bash code/rl_prep_all.sh
set -euo pipefail
HS=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT; RL=$HS/relabel
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
T=${OMP_NUM_THREADS:-2}; export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T PYTHONUNBUFFERED=1
DAYS="2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05"   # 15 days; 2020-02-19 left out (single-shank layout)
cd "$HS"; mkdir -p "$RL/logs" "$RL/results"
echo "== 1. links $(date +%T)"
for D in $DAYS; do
  S=AL036_$D; mkdir -p "$RL/runs/$S"
  for H in orig_h1 orig_h2; do
    [[ -e $HS/runs/$S/$H/_WAVEFORMS_SUCCESS ]] || { echo "MISSING $HS/runs/$S/$H"; exit 1; }
    [[ -e $RL/runs/$S/$H ]] || ln -s "$HS/runs/$S/$H" "$RL/runs/$S/$H"
  done
done
echo "== 2. inputs $(date +%T)"
$PY code/rl_build_inputs.py $DAYS 2>&1 | grep -v -i warning | tail -40
$PY code/rl_slt.py $DAYS 2>&1 | grep -v -i warning | tail -40
echo "== 3. ours $(date +%T)"
$PY code/rl_ours.py $DAYS 2>&1 | grep -v -i warning | grep "\[ours\]"
[[ -e runs/motion/2020-08-05_shank0_rigid.npz ]] || $PY code/al_frag.py motion $DAYS 2>&1 | grep -v -i warning
$PY code/al_frag.py run --relabel $DAYS 2>&1 | grep -v -i warning | grep "al-frag"
for D in $DAYS; do
  for F in dant_input/$D/units.csv slt/$D.npz dant_settings/slt_$D.json um_input/AL036_${D}h1 um_input/AL036_${D}h2 \
           results/ours_$D.csv results/ours_frag_dredge_$D.csv; do
    [[ -e $RL/$F ]] || { echo "MISSING $RL/$F"; exit 1; }
  done
done
echo "== prep done $(date +%T): all inputs present"
