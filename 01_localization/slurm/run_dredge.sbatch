#!/bin/bash
# DREDge AP drift estimation, one (session × method × shank) per array task.
# Reads a manifest file built by submit_dredge.sh — each line is
#   <session>,<method>,<shank>
# and SLURM_ARRAY_TASK_ID indexes into it (1-based).
#
# Usage:
#   MANIFEST=/scratch/.../dredge_manifest.csv \
#   sbatch --array=1-162%24 slurm/run_dredge.sbatch

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=dredge
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/dredge_%A_%a.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/dredge_%A_%a.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${MANIFEST:-}" ]; then
    echo "ERROR: MANIFEST env var not set." >&2
    exit 2
fi
if [ ! -f "${MANIFEST}" ]; then
    echo "ERROR: MANIFEST file not found: ${MANIFEST}" >&2
    exit 2
fi

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${MANIFEST}")
if [ -z "${LINE}" ]; then
    echo "ERROR: empty line at index ${SLURM_ARRAY_TASK_ID} in ${MANIFEST}" >&2
    exit 2
fi

SESSION=$(echo "${LINE}" | cut -d, -f1)
METHOD=$( echo "${LINE}" | cut -d, -f2)
SHANK=$(  echo "${LINE}" | cut -d, -f3)

EXTRA_ARGS=""
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --overwrite"
fi

echo "[dredge.sbatch] task=${SLURM_ARRAY_TASK_ID} SESSION=${SESSION} METHOD=${METHOD} SHANK=${SHANK} JOB=${SLURM_JOB_ID} $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/run_dredge.py \
                --session ${SESSION} --method ${METHOD} --shank ${SHANK} ${EXTRA_ARGS}"

echo "[dredge.sbatch] done at $(date)"
