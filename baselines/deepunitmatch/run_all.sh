#!/bin/bash
# DeepUnitMatch (+ SLT) on every half-session test pair. Order: clean runs first
# (default model on MEArec / extra-motion, held-out m6_2 model on AL032), then the reference runs
# (default model on AL032, which it was trained on; m6_2 on the new datasets). Idempotent per run.
set -uo pipefail
ST=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
R="$PY $ST/DeepUnitMatch_GT/code/dum_run.py"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export DUM_TMP=${DUM_TMP:-/scratch/tjv235/tmp}
XR=$(ls $ST/ExtraDatasets_GT/trackers/um_input | sed -n 's/h1$//p' | sort -u)
XL=$(ls $ST/ExtraDatasets_GT/relabel/trackers/um_input | sed -n 's/h1$//p' | sort -u)
AR=$(ls $ST/HalfSession_GT/trackers/um_input | sed -n 's/^AL032_\(.*\)h1$/\1/p' | sort -u)
AL=$(ls $ST/HalfSession_GT/relabel/um_input | sed -n 's/^AL032_\(.*\)h1$/\1/p' | sort -u)
echo "START $(date)"
$R --test xd_resort  --ckpt default $XR
$R --test xd_relabel --ckpt default $XL
$R --test al_resort  --ckpt m6_2 $AR
$R --test al_relabel --ckpt m6_2 $AL
$R --test al_resort  --ckpt default $AR
$R --test al_relabel --ckpt default $AL
$R --test xd_resort  --ckpt m6_2 $XR
$R --test xd_relabel --ckpt m6_2 $XL
echo "ALLDONE $(date)"
