#!/bin/bash
#SBATCH --job-name=a36_v1
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_v1_%j.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_v1_%j.err
# 2026-11-13: SLT_Tracker v1 (fragment-aware rules + SLT network + DREDge) and the no-range versions on the AL036
# re-sort test, all 15 days in one process (code/al_frag.py run; checks itself against the original-rules output of
# the tracker array), then the scorer. Submit with --dependency=afterok:<a36_trackers job>.
set -uo pipefail
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
$PY code/al_frag.py run 2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05 2>&1 | grep -v -i warning | grep -E "al-frag|Error|Traceback"
$PY code/hs_score.py 2>&1 | tail -40
echo "done=$(date)"
