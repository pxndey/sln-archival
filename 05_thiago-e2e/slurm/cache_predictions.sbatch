#!/bin/bash
#SBATCH --job-name=cache_pred
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/cache_pred_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/cache_pred_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1

# One-time GPU pass per (model, H5) → caches the per-spike corrected GLOBAL xyz
# into runs/<run>/predictions__<stem>.npy. After this, every comparison plot
# script reads the cache and runs CPU-only.
#
# Submit per stem (one job runs all matching e2e runs for that stem):
#   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
#          RUNS="e2e_a0_head_plus_last_dataset1_p1 exp01_a0_head_plus_last_dataset1_p1 exp03a_head_plus_last_dataset1_p1" \
#          slurm/cache_predictions.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:?H5_PATH required}"
RUNS="${RUNS:?RUNS required (space-separated)}"
BATCH="${BATCH:-8192}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  RUNS=$RUNS"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 cache_predictions.py --runs ${RUNS} --batch-size '${BATCH}'"

echo "done date=$(date)"
