#!/bin/bash
#SBATCH --job-name=a36_trk
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --array=0-14
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_trk_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_trk_%A_%a.err
# 2026-11-13: every tracker on one AL036 day's re-sorted halves (task i = day i of 15): UnitMatch +/- SLT,
# pyDANT +/- SLT, ours with the original rules (code/hs_run_trackers.sh), then DeepUnitMatch +/- SLT with the
# held-out model m6_2 (never saw AL036; written as dum6_*) and the shipped model (dum_*, trained on AL036 too).
# 4 shanks (AL031 had 1), so 3 h instead of 2. Finished outputs are skipped, so re-submitting is safe.
DAYS=(2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05)
DAY=${DAYS[$SLURM_ARRAY_TASK_ID]}
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NJ=8
echo "task=$SLURM_ARRAY_TASK_ID day=$DAY host=$(hostname) start=$(date)"
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/hs_run_trackers.sh "$DAY"
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/DeepUnitMatch_GT/code
for CK in m6_2 default; do
  $PY dum_run.py --test a36_resort --ckpt $CK "$DAY" 2>&1 | grep -E "^\[dum\]|Error|FAILED" || true
done
echo "done=$(date)"
