#!/bin/bash
#SBATCH --job-name=a36_prep
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_prep_%j.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/slurm_logs/a36_prep_%j.err
# 2026-11-13: AL036 re-sort test inputs for all 15 days (code/prep_all.sh). Submit after the SLT network job
# (al036_NN run_sltnn_al036.sbatch); the tracker array waits on this one and only starts if every input exists.
set -euo pipefail
export OMP_NUM_THREADS=8
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/prep_all.sh
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
for D in 2020-02-14 2020-02-20 2020-02-24 2020-02-25 2020-02-27 2020-03-05 2020-03-11 2020-03-19 2020-03-31 2020-04-15 2020-05-15 2020-06-03 2020-07-01 2020-08-04 2020-08-05; do
  for F in trackers/units/$D.csv trackers/slt/$D.npz trackers/um_input/AL036_${D}h1 trackers/um_input/AL036_${D}h2 \
           trackers/dant_input/$D trackers/dant_settings/slt_$D.json runs/motion/${D}_shank3_rigid.npz; do
    [[ -e $F ]] || { echo "MISSING $F"; exit 1; }
  done
done
echo "all inputs present"
