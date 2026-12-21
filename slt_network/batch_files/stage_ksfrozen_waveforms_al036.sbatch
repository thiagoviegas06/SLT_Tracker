#!/bin/bash
#SBATCH --job-name=ksstage_al036
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/slurm_logs/ksstage_al036_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/slurm_logs/ksstage_al036_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-14
#
# 2026-11-13: AL036 (third animal, 4-shank NP2.0) -- stage the original Kilosort sort's good-unit spikes as
# (n, 10, 90) bandpass+CMR waveform memmaps into al036_NN/waveforms/, exactly as AL031
# (al031_NN/batch_files/stage_ksfrozen_waveforms_al031.sbatch: --no-reference --good-only).
# 15 sessions: 2020-02-19 is left out (recorded on shank 0 only, a different channel layout).
# ~1.5-2.1 M good spikes per session (AL031: ~1.3 M took 26-44 min), so 4 h is ample. ~100 GB in total.
set -euo pipefail
ROOT=/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/ks_localization
A36=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN
DATA_ROOT=/scratch/tjv235/AL036
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
SESSIONS=(AL036_2020-02-14 AL036_2020-02-20 AL036_2020-02-24 AL036_2020-02-25 AL036_2020-02-27 AL036_2020-03-05
          AL036_2020-03-11 AL036_2020-03-19 AL036_2020-03-31 AL036_2020-04-15 AL036_2020-05-15 AL036_2020-06-03
          AL036_2020-07-01 AL036_2020-08-04 AL036_2020-08-05)
SESSION="${SESSIONS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="$A36/waveforms/$SESSION"; mkdir -p "$OUT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
echo "=== $(date) task $SLURM_ARRAY_TASK_ID : $SESSION host=$(hostname) ==="
cd "$ROOT/code"
"$PY" stage_ksfrozen_waveforms.py "$DATA_ROOT/$SESSION" "$OUT_DIR" --mode bandpass_cmr --no-reference --good-only ${FORCE:+--force}
echo "=== $(date) done: $SESSION ==="; ls -la "$OUT_DIR"
