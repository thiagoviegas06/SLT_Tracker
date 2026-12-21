#!/bin/bash
#SBATCH --job-name=a36_rltrk
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --array=0-14
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_rltrk_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_rltrk_%A_%a.err
# 2026-11-13: AL036 relabelled test, baseline trackers on one day (task i = day i of 15): UnitMatch +/- SLT,
# pyDANT +/- SLT, DeepUnitMatch +/- SLT (held-out m6_2 and shipped). code/rl_run_day.sh; finished outputs are skipped.
DAYS=(2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NJ=8
echo "task=$SLURM_ARRAY_TASK_ID day=${DAYS[$SLURM_ARRAY_TASK_ID]} host=$(hostname) start=$(date)"
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/rl_run_day.sh "${DAYS[$SLURM_ARRAY_TASK_ID]}"
echo "done=$(date)"
