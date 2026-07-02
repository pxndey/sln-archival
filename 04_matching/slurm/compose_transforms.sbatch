#!/bin/bash
# Compose within + cross translations into bin_to_global.csv. Tiny job.

#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --job-name=compose_tx
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/compose_tx_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/compose_tx_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

CODE=/scratch/ap7151/neurips-week/04_matching
WITHIN_ROOT="${WITHIN_ROOT:-${CODE}/results/within}"
CROSS_CSV="${CROSS_CSV:-${CODE}/results/cross/cross_recording_alignment.csv}"
OUT="${OUT:-${CODE}/results/composed/bin_to_global.csv}"

echo "[compose_tx] starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        python3 ${CODE}/compose_transforms.py \
            --within-root '${WITHIN_ROOT}' \
            --cross-csv '${CROSS_CSV}' \
            --out '${OUT}'"

echo "[compose_tx] done at $(date)"
