#!/bin/bash
# Stage 1 — manual_AL032 cohort: detect-driven H5 build from raw .cbin.
# Submitted via submit_al032_manual_pipeline.sh. Account + partition picked
# at sbatch invocation time (see submitter); defaults below assume the
# torch_pr_62_tandon_priority / cs combo.
#
# Required env: SESSION (e.g. manual_AL032_2019-11-21).
# Optional env: OVERWRITE=1 to overwrite an existing H5.

#SBATCH --account=torch_pr_62_general
#SBATCH --partition=cs
#SBATCH --job-name=manual_al032_build
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/manual_al032_build_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/manual_al032_build_%x_%j.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[manual_al032_build.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/al032_manual/build_h5.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[manual_al032_build.sbatch] done at $(date)"
