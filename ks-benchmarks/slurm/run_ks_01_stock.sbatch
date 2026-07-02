#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=l40s_public
#SBATCH --job-name=ks_01_stock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ks_01_stock_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ks_01_stock_%x_%j.err

# Config 1 — stock iblsorter (KS2.5) with drift correction ON.
# Pre-stages .bin to $SLURM_TMPDIR before sorting.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[ks_01_stock] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[ks_01_stock] node=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo n/a)"
echo "[ks_01_stock] SLURM_TMPDIR=${SLURM_TMPDIR:-<unset>}"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        DART_MAX_JOBS=0 \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/run_ks_01_stock.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[ks_01_stock] done at $(date)"
