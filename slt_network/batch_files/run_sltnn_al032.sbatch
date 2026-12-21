#!/bin/bash
#SBATCH --job-name=nnloc_al032
#SBATCH --account=<your_slurm_account>
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nnloc_%A_%a.out
#SBATCH --error=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/slurm_logs/nnloc_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --array=0-11
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#
# Localize the frozen-KS AL032 population -- ALL 49,371,491 pooled rows -- with either
# a transferred SLT-NN v3 arm or one of OUR NN4 checkpoints. One script, because V4Net is
# v3's architecture with a swappable Omega: the NNLS, the eval_ksfrozen_chunk.py schema and
# the verified PartSet compatibility are shared, and only the model setup differs (PLAN §12.8).
#
#   v3 transfer arm:
#     ARM=ref_s1 sbatch --export=ALL batch_files/run_sltnn_al032.sbatch
#
#   NN4 refit (§12.7 -> §12.8) -- V4CKPT wins over ARM when both are set:
#     V4CKPT=$PWD/runs/nn4_al032_frozen/ckpt.pt \
#       sbatch --export=ALL batch_files/run_sltnn_al032.sbatch
#
# The v4 path takes its spatial dictionary FROM THE CHECKPOINT (`pos = cpos[idn]` is a
# one-hot into the dictionary the network was trained against, so a different one silently
# re-labels every source) and refuses a --mode that disagrees with the checkpoint's own
# provenance. Outputs are tagged nnv4_<arm> and stamp model = sltnn_v4:<arm>, so a v4 part
# can never be mistaken for a v3 one.
#
# ⚠️ Export variables into the environment FIRST, then pass --export=ALL alone. Never
#    `--export=ALL,ARM=...`: any value containing a space breaks the parse, and a stale
#    MODE=raw in the submitting shell silently overrode the script default once already
#    (SESSION_2026-09-15 sec 6a).
#
# Timing measured on 4 CPU threads, 2026-09-18: ~63 s fixed startup (12-session pooled
# loader + measure_var + dictionary rebuild) then ~2,650 spikes/s. A 1/12 chunk of
# ~4.1 M spikes is ~26 min, so the 1 h request has ~2x headroom and stays inside the
# backfill window the `cs` queue rewards (short requests schedule, 8 h ones sit PENDING).
set -euo pipefail

ARM="${ARM:-ref_s1}"
WHICH="${WHICH:-best.pt}"
# Set V4CKPT to relocalize with an NN4 checkpoint instead of a v3 arm. Empty = v3 path,
# byte-identical to what this script did before v4 existed.
V4CKPT="${V4CKPT:-}"
# ⚠️ DELIBERATE EXCEPTION to the project-wide raw default (2026-09-18). His network trained
# on bandpass 300-6000 + CMR; his "raw" tag means "not TPCA", not "unfiltered". A transfer
# arm must match his input distribution. See AL032_NN_PLAN.md sec 9.2.
MODE="${MODE:-bandpass_cmr}"
NCHUNKS="${NCHUNKS:-12}"
BATCH="${BATCH:-1024}"

# One BLAS thread per allocated CPU and no more. Oversubscription (OMP_NUM_THREADS x an
# inner parallel map) cost this project 227x once; keep it pinned.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

PY="${PY:-/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python}"
CODE=/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/code

# Fail fast, before the ~63 s pooled loader, and on the task that can still report it.
if [[ -n "$V4CKPT" ]]; then
    [[ -f "$V4CKPT" ]] || { echo "no such checkpoint: $V4CKPT" >&2; exit 1; }
    MODEL_ARGS=(--v4-ckpt "$V4CKPT")
    echo "v4ckpt=$V4CKPT mode=$MODE chunk=${SLURM_ARRAY_TASK_ID}/${NCHUNKS}"
else
    MODEL_ARGS=(--arm "$ARM" --which "$WHICH")
    echo "arm=$ARM which=$WHICH mode=$MODE chunk=${SLURM_ARRAY_TASK_ID}/${NCHUNKS}"
fi
# DICT is normally unset: the v4 path defaults it from the checkpoint, which is the only
# value that is correct. Override only to audit, never to "fix" a tag mismatch.
# ⚠️ `[[ ... ]] && cmd` would ABORT the script under `set -e` whenever the test is false,
# which is the normal case here. Use a real if.
if [[ -n "${DICT:-}" ]]; then MODEL_ARGS+=(--dict-tag "$DICT"); fi
if [[ -n "${TAG:-}" ]];  then MODEL_ARGS+=(--tag "$TAG");       fi
echo "python=$PY  OMP_NUM_THREADS=$OMP_NUM_THREADS"

# ⚠️ The interpreter is NOT interchangeable. The 10-slot channel lookup is rebuilt with
# np.argsort over tied distances, whose order is numpy-version dependent (1.23.5 vs 1.26.4
# agree on only 45/384 rows). The adapter verifies against al032_NN/channel_slot_ids.npy
# and aborts on mismatch, but use the pinned PY and the check stays quiet.
# ⚠️ NO `srun`. It failed at submit in this tree with "Unable to create step for job: More
# processors requested than permitted" (job 17960854, 2026-09-18) -- the step inherits
# SLURM_CPUS_PER_TASK and asks for CPUs the allocation will not grant back. Each array task
# is ONE python process, so the step wrapper buys nothing.
"$PY" "$CODE/run_sltnn_al032.py" \
    "${MODEL_ARGS[@]}" --mode "$MODE" \
    --chunk "${SLURM_ARRAY_TASK_ID}" --n-chunks "$NCHUNKS" \
    --batch "$BATCH" --device cpu --progress
