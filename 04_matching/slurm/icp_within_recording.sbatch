#!/bin/bash
# Per-recording 2D ICP (anchor + sliding) on a single AL032 (or compatible)
# H5. Pass H5 + OUT_DIR via --export, e.g.:
#   sbatch --export=ALL,H5=/path/to/AL032_2019-11-21.h5,OUT_DIR=results/within/AL032_2019-11-21 \
#          slurm/icp_within_recording.sbatch

#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --job-name=icp_within
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/icp_within_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/icp_within_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${H5:-}" ]; then
    echo "ERROR: H5 env var not set." >&2
    exit 2
fi
if [ -z "${OUT_DIR:-}" ]; then
    echo "ERROR: OUT_DIR env var not set." >&2
    exit 2
fi
MODE="${MODE:-both}"
CHUNK_SIZE_S="${CHUNK_SIZE_S:-1.0}"

CODE=/scratch/ap7151/neurips-week/04_matching
echo "[icp_within] H5=${H5}  OUT_DIR=${OUT_DIR}  MODE=${MODE}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${CODE}/icp_within_recording.py \
            --h5 '${H5}' \
            --chunk-size-s ${CHUNK_SIZE_S} \
            --mode ${MODE} \
            --out-dir '${OUT_DIR}'"

echo "[icp_within] done at $(date)"
