#!/bin/bash
#SBATCH --job-name=nn4_scale
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-3%2
#SBATCH --requeue
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nn4_scale_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nn4_scale_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#
# Training-data scaling for the searched-selector NN4 (2026-09-29, user request).
# Identical to train_nn4_s1time.sbatch's `search` arm -- same selector, budget (12 x 4,000
# steps from a 2 M-spike cache), batch, lr, seed -- except the split and the codebook, which
# is re-extracted from each arm's own fit block (extract_codebook_al032.py, 200k spikes, 35 deg).
#
#   task 0  scale_s1to3_search_s1   sessions 1-3,  first 80% of each (80/10/10)
#   task 1  scale_s1to6_search_s1   sessions 1-6,  first 80% of each (80/10/10)
#   task 2  scale_s1to9_search_s1   sessions 1-9,  first 30% of each (30/10/60)
#   task 3  scale_s1to12_search_s1  sessions 1-12, first 30% of each (30/10/60)
#   task 4  scale_s1to12_502030_search_s1  sessions 1-12, first 50% of each (50/20/30), added 2026-09-30
#           (not in the default --array=0-3; submit with --array=4)
#
# The session-1 arm (80% of session 1) is the existing runs/s1time_search_s1.
#
#   sbatch batch_files/train_nn4_scale.sbatch
#
# SELECTOR=deployed (added 2026-10-01): the submitted net's selector -- learned atom, per-atom
# learned lag, min_sep 0 (the s1time_deployed control's line, verbatim) -- on the same split,
# codebook, budget and seed. Outputs runs/scale_<tag>_deployed_s<seed>. The session-1 arm is the
# existing runs/s1time_deployed_s{1,2,3}.
#   SELECTOR=deployed sbatch --export=ALL --array=0-4%2 batch_files/train_nn4_scale.sbatch
#   SEED=2 sbatch --export=ALL batch_files/train_nn4_scale.sbatch     # another seed
set -euo pipefail
ROOT=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN
PY=/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python
DICT=lrn512_ksfrozen_al032_12sess_shankall_good_exp_M8_kmeans_mpfix
SEED=${SEED:-1}
TAGS=(s1to3 s1to6 s1to9 s1to12 s1to12_502030)
SPLITS=(AL032_s1to3_time_801010_gap10 AL032_s1to6_time_801010_gap10
        AL032_s1to9_time_301060_gap10 AL032_s1to12_time_301060_gap10
        AL032_s1to12_time_502030_gap10)
i=${SLURM_ARRAY_TASK_ID:?run as an array job}
TAG=${TAGS[$i]}
SPLIT="$ROOT/runs/splits/${SPLITS[$i]}"
INIT="$ROOT/runs/codebook_${TAG}train_bandpass_cmr_M16_c35/temporal_init.pt"
[[ -f $SPLIT/manifest.json ]] || { echo "missing split $SPLIT" >&2; exit 1; }
[[ -f $INIT ]] || { echo "missing codebook $INIT" >&2; exit 1; }
SELECTOR=${SELECTOR:-search}
case $SELECTOR in
  search)   SEL=(--q-mode search --lag-per-atom 0 --tau-max 45 --tau-grid-step 1.0 --min-sep 4.0) ;;
  deployed) SEL=(--q-mode learned --lag-per-atom 1 --tau-max 45 --min-sep 0.0) ;;
  *) echo "SELECTOR must be search or deployed" >&2; exit 1 ;;
esac
BUDGET=(--cycles 12 --nn-steps 4000 --cache-spikes 2000000 --pool-spikes 200000 --val-spikes 50000)
NAME="scale_${TAG}_${SELECTOR}_s${SEED}"
OUT="$ROOT/runs/$NAME"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
cd "$ROOT"
echo "host $(hostname)  $(date)  job ${SLURM_ARRAY_JOB_ID:-?}_${i}  restart ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "arm=$NAME split=$SPLIT init=$INIT"
"$PY" code/train_nn4_al032.py \
    --arm "$NAME" --out "$OUT" --teach none \
    --split-dir "$SPLIT" --init "$INIT" --dict-tag "$DICT" --mode bandpass_cmr \
    "${SEL[@]}" "${BUDGET[@]}" \
    --batch 256 --lr 3e-4 --seed "$SEED" --val-seed 0 --device "${DEVICE:-cuda}" \
    --resume
date
