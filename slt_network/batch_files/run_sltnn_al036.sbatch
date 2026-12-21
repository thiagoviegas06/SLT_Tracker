#!/bin/bash
#SBATCH --job-name=nnloc_al036
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/slurm_logs/nnloc_al036_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/slurm_logs/nnloc_al036_%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --array=0-7
#
# 2026-11-13: the SLT network on AL036's staged spikes, cross-animal: AL032's scale_s1to12_502030 network (the one
# AL032's tests use; AL031 used its own mirror). AL036 was never seen by it. Same driver and settings as
# al031_NN/batch_files/run_sltnn_cross.sbatch; the probe tables are rebuilt for AL036 (load_v4_arm, animal=).
# 8 chunks of ~3.5 M spikes, ~25 min each at ~2,650 spikes/s. Parts -> al036_NN/runs/<rec_label>/parts_nnv4_<net>/.
# Needs every staging task finished (submit with --dependency=afterok:<staging job>).
set -euo pipefail
R=/scratch/tjv235/lab_research/fall_2026/ICLR_push
CKPT=$R/al032_NN/runs/scale_s1to12_502030_search_s1/ck_cycle12.pt
NCH=8; CHUNK=${SLURM_ARRAY_TASK_ID:?run as an array job}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
echo "host $(hostname)  $(date)  job ${SLURM_ARRAY_JOB_ID}_${CHUNK}  ckpt=$CKPT chunk=$CHUNK/$NCH"
"$PY" "$R/al032_NN/code/run_sltnn_al032.py" --v4-ckpt "$CKPT" --animal AL036 --mode bandpass_cmr \
    --chunk "$CHUNK" --n-chunks "$NCH" --batch 1024 --device cpu --progress --out "$R/al036_NN/runs"
echo "done $(date)"
