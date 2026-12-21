#!/bin/bash
#SBATCH --job-name=a36_rlprep
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_rlprep_%j.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_rlprep_%j.err
# 2026-11-13: AL036 relabelled test, inputs for all 15 days + our tracker (all versions): code/rl_prep_all.sh.
# Exits non-zero if any input is missing, so the dependent tracker array does not start.
export OMP_NUM_THREADS=8
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/rl_prep_all.sh
