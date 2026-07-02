#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=prep_ext_drift
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/prep_ext_drift_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/prep_ext_drift_%x_%j.err

# Run spikeinterface's dredge_ap on H5 peaks+localizations and save the
# Motion folder to outputs/prep/${SESSION}/ext_drift/. CPU-only.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[prep_ext_drift] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/prep_external_drift.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[prep_ext_drift] done at $(date)"
