#!/bin/bash
# Half-session ground truth: one (session, part) per array task.
#   0..23  -> 12 sessions x {h1, h2}   (each half sorted on its own)
#   24..35 -> 12 full sessions         (same sorter, reference for the ground truth;
#                                       also extracts the original units cut at the midpoint)
# Steps: decompress window (.cbin -> .bin) -> iblsorter/KS2.5 (stock, drift on) -> UnitMatch-style
# waveforms (CV halves = quarters inside a half) -> delete the temporary .bin.
# Re-running a task skips finished steps (_SORT_SUCCESS / _WAVEFORMS_SUCCESS markers).
#
# Submit (login node):
#   sbatch --array=0-23%8  batch_files/hs_sort.sbatch      # halves
#   sbatch --array=24-35%4 batch_files/hs_sort.sbatch      # full-session reference
# %N caps concurrent tasks: each holds a 22-63 GB .bin in work/ until it finishes.
#SBATCH --job-name=hs_sort
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/slurm_logs/%x_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/slurm_logs/%x_%A_%a.err
set -euo pipefail

I=${SLURM_ARRAY_TASK_ID:?run as an array job}
ROOT=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT
CODE=$ROOT/code
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
SING=/share/apps/apptainer/bin/singularity
IMG=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
OVL=/scratch/ap7151/_ENVS/environment.ext3
SITE=/scratch/am15577/UnitMatch/Post_Neurips/Figs/fig3/downstream_kilosort/code/sitecompat

read SESSION PART < <($PY -c "import sys; sys.path.insert(0,'$CODE'); import hs_config as C; print(*C.task($I))")
WORK=$ROOT/work/$SESSION/$PART
RUN=$ROOT/runs/$SESSION/$PART
echo "task=$I session=$SESSION part=$PART job=${SLURM_JOB_ID} host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 || true

# keep the GPU above the idle-watchdog floor during CPU-only stages (stays idle while the sorter is busy)
source /scratch/am15577/UnitMatch/Post_Neurips/Figs/fig3/ks_trace_corrected/keepalive.sh
start_keepalive

if [ -f "$RUN/sorter_output/_SORT_SUCCESS" ] && [ -f "$RUN/_WAVEFORMS_SUCCESS" ] && \
   { [ "$PART" != full ] || [ -f "$ROOT/runs/$SESSION/orig_h2/_WAVEFORMS_SUCCESS" ]; }; then
  echo "[skip] all steps done"; rm -rf "$WORK"; exit 0
fi

echo "== 1. decompress $(date)"
$PY "$CODE/hs_make_bin.py" "$I"

echo "== 2. sort $(date)"
"$SING" exec --nv --overlay "$OVL:ro" "$IMG" /bin/bash -lc \
  "source /ext3/env.sh && export PYTHONPATH='$SITE:$CODE:\${PYTHONPATH:-}' && python3 '$CODE/hs_sort.py' $I"

echo "== 3. waveforms $(date)"
$PY "$CODE/hs_extract_waveforms.py" "$I"

stop_keepalive
echo "== 4. cleanup $(date)"
rm -rf "$WORK"
echo "done=$(date) -> $RUN"
