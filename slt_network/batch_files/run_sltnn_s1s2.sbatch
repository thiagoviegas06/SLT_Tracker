#!/bin/bash
#SBATCH --job-name=nnloc_s1s2
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nnloc_s1s2_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nnloc_s1s2_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --array=0-11
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#
# Relocalize AL032 sessions 1-2 (2019-11-21, 2019-11-22) with the session-1 time-split
# networks, for the two-session tracking test (pyDANT+SLT, UnitMatch+SLT).
#
#   sbatch batch_files/run_sltnn_s1s2.sbatch                            # chunks 0-1 (sessions 1-2)
#   CHUNKS="7 8" sbatch --export=ALL batch_files/run_sltnn_s1s2.sbatch  # 2020-03-06 (long-gap test)
#   CHUNKS="2 3 4 5 6 9 10 11" sbatch --export=ALL --array=0-47 batch_files/run_sltnn_s1s2.sbatch
#                                                                        # the rest of the 12 sessions
#
# Task i -> network NETS[i / n], chunk CHUNKS[i % n] of 12, n = number of CHUNKS (default
# CHUNKS="0 1"). The array must be 0 .. 6*n - 1 (or len(NETS)*n - 1 with NETS overridden:
# NETS="s1time_search_s1 s1time_deployed_s2" is a space-separated override).
# Session -> chunk (pooled rows, ksjoin boundaries): 2020-03-06 = rows 32,171,549..36,896,312
# = chunks 7-8. Pooled rows are session-ordered and
# chunks 0-1 of 12 cover rows 0..8,228,581, which contains ALL of sessions 1 and 2
# (session 1 = rows 0..3,327,398; session 2 ends before 6.5 M) plus the start of session 3,
# so every session-1/2 unit gets its complete spike train. The join is then run with
# --allow-incomplete and only the 544 session-1/2 units are used downstream.
#
# The submitted 12-session network (nn4_al032_frozen) already has all 12 parts; it is not
# rerun here.
#
# Each checkpoint records the pinned NN4 source it was trained with (provenance.his_src =
# vendor/nn4_v4_43c256bc4b42); run_sltnn_al032.py now loads that copy by default. His live
# v4_model.py / sltnn/decoder.py have drifted from it again (checked 2026-09-28).
#
# Timing (run_sltnn_al032.sbatch, 8 CPUs): ~63 s startup, then ~2,650 spikes/s on 4 threads,
# so a 4.1 M-row chunk is ~26 min; 1 h leaves headroom.
set -euo pipefail

NN=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN
read -r -a NETS <<< "${NETS:-s1time_search_s1 s1time_search_s2 s1time_search_s3 s1time_deployed_s1 s1time_deployed_s2 s1time_deployed_s3}"
read -r -a CH <<< "${CHUNKS:-0 1}"
n=${#CH[@]}
i=${SLURM_ARRAY_TASK_ID}
(( i < ${#NETS[@]} * n )) || { echo "task $i out of range: ${#NETS[@]} nets x $n chunks" >&2; exit 1; }
NET=${NETS[$((i / n))]}
CHUNK=${CH[$((i % n))]}
CKPT=$NN/runs/$NET/ck_cycle12.pt
[[ -f "$CKPT" ]] || { echo "no such checkpoint: $CKPT" >&2; exit 1; }

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python

echo "host $(hostname)  $(date)  job ${SLURM_ARRAY_JOB_ID}_${i}  net=$NET chunk=$CHUNK/12"
# NO srun (see run_sltnn_al032.sbatch: the step inherits CPUs the allocation won't grant).
"$PY" "$NN/code/run_sltnn_al032.py" --v4-ckpt "$CKPT" --mode bandpass_cmr \
    --chunk "$CHUNK" --n-chunks 12 --batch 1024 --device cpu --progress
