#!/bin/bash
# 2026-11-13: AL036 re-sort test, everything before the per-day trackers (same steps as AL031_GT/code/prep_rest.sh):
#   ksjoin (pooled SLT rows), answer keys, unit QC, final key, spike map, tracker inputs, pyDANT SLT settings, and
#   DREDge motion per day and shank (used by SLT_Tracker v1 in both tests).
# Needs: all 48 sorts (done), staging + SLT network parts (al036_NN). 15 days; 2020-02-19 left out.
set -uo pipefail
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTHONUNBUFFERED=1
DAYS="2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05"
J=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/runs/ksfrozen_al036_15sess_bandpass_cmr_good_shankall/ksjoin_al036_15sess_good.npz
echo "== ksjoin $(date +%T)"
[[ -f $J ]] || $PY /scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/code/make_ksjoin_al036.py
echo "== answer keys $(date +%T)"
$PY code/hs_ground_truth.py --ref ibl 2>&1 | grep -v skipped | tail -18
$PY code/hs_ground_truth.py --ref orig 2>&1 | grep -v skipped | tail -18
echo "== QC, final key, spike map $(date +%T)"
$PY code/hs_unit_qc.py $DAYS 2>&1 | tail -32
$PY code/hs_final_gt.py $DAYS 2>&1 | tail -18
$PY code/hs_map_spikes.py $DAYS 2>&1 | tail -16
echo "== tracker inputs $(date +%T)"
$PY code/hs_tracker_inputs.py $DAYS 2>&1 | tail -18
$PY - <<'PYEOF'
import json
base = json.load(open("trackers/dant_settings/plain.json"))
TR = "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/trackers"
for d in "2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05".split():
    s = json.loads(json.dumps(base)); s["clustering"]["features"] = ["Waveform", "AutoCorr", "SLT"]
    s["clustering"]["slt_similarity_path"] = f"{TR}/dant_input/{d}/SLT_similarity_matrix_wgtsqrt_fisherz.npy"
    json.dump(s, open(f"trackers/dant_settings/slt_{d}.json", "w"), indent=1)
print("dant settings written")
PYEOF
echo "== DREDge motion $(date +%T)"
$PY code/al_frag.py motion $DAYS 2>&1 | grep -v -i warning | tail -70
echo "== prep done $(date +%T)"
