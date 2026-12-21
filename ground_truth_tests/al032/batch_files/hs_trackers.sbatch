#!/bin/bash
#SBATCH --job-name=hs_trackers
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --array=0-10
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/slurm_logs/hs_trackers_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/slurm_logs/hs_trackers_%A_%a.err
# The 5 methods on one day's re-sorted halves (task i = day i of the 11, Mar 19 dropped).
# Needs code/hs_tracker_inputs.py to have run once (it has, 2026-11-05).
DAYS=(2019-11-21 2019-11-22 2019-12-03 2019-12-13 2020-01-07 2020-01-16 2020-02-04 2020-02-19 2020-03-06 2020-03-31 2020-06-03)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NJ=8
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code/hs_run_trackers.sh "${DAYS[$SLURM_ARRAY_TASK_ID]}"
