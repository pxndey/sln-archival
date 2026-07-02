#!/bin/bash
# Plot anchor tracks for one recording. Pass H5 + ANCHOR_CSV + OUT_DIR via
# --export.

#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --job-name=anchor_tracks
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/anchor_tracks_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/anchor_tracks_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${H5:-}" ] || [ -z "${ANCHOR_CSV:-}" ] || [ -z "${OUT_DIR:-}" ]; then
    echo "ERROR: H5, ANCHOR_CSV, and OUT_DIR must all be set." >&2
    exit 2
fi
N_ANCHORS="${N_ANCHORS:-8}"
CHUNK_SIZE_S="${CHUNK_SIZE_S:-1.0}"

CODE=/scratch/ap7151/neurips-week/04_matching
echo "[anchor_tracks] H5=${H5} starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${CODE}/anchor_tracks.py \
            --h5 '${H5}' \
            --anchor-csv '${ANCHOR_CSV}' \
            --out-dir '${OUT_DIR}' \
            --chunk-size-s ${CHUNK_SIZE_S} \
            --n-anchors ${N_ANCHORS}"

echo "[anchor_tracks] done at $(date)"
