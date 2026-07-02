#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=l40s_public
#SBATCH --job-name=iblsorter
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/iblsorter_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/iblsorter_%x_%j.err

# Stage K1: run IBL Kilosort 2.5 on a single session.
# Time limit 2h keeps each job inside the GPU-util-kill window.
# Drift correction is disabled in run_iblsorter.py (nblocks=0).
# Pre-stages .bin to $SLURM_TMPDIR before sorting (Tier-1 GPU-util fix).

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[iblsorter] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[iblsorter] node=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo n/a)"
echo "[iblsorter] SLURM_TMPDIR=${SLURM_TMPDIR:-<unset>}"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/run_iblsorter.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[iblsorter] done at $(date)"
