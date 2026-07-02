#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=loc_h5_detect
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/loc_h5_detect_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/loc_h5_detect_%x_%j.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[run_session_detect.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/build_session_h5_detect.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[run_session_detect.sbatch] done at $(date)"
