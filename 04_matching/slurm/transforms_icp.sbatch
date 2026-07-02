#!/bin/bash
# Per-bin 3D transforms via Kabsch ICP correspondences. Pass H5 + OUT_DIR +
# (optional) INIT_2D_CSV via --export, e.g.:
#   sbatch --export=ALL,H5=/path/to/AL032_2019-11-21.h5,\
#OUT_DIR=results/transforms_icp/AL032_2019-11-21,\
#INIT_2D_CSV=results/within/AL032_2019-11-21/icp_anchor_metrics.csv \
#       slurm/transforms_icp.sbatch

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=tx_icp
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/tx_icp_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/tx_icp_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${H5:-}" ] || [ -z "${OUT_DIR:-}" ]; then
    echo "ERROR: H5 and OUT_DIR must both be set." >&2
    exit 2
fi
ANCHOR_BIN="${ANCHOR_BIN:-0}"
CHUNK_SIZE_S="${CHUNK_SIZE_S:-1.0}"
INIT_2D_CSV="${INIT_2D_CSV:-}"

CODE=/scratch/ap7151/neurips-week/04_matching
echo "[tx_icp] H5=${H5}  OUT_DIR=${OUT_DIR}  ANCHOR_BIN=${ANCHOR_BIN}  starting at $(date)"

INIT_FLAG=""
if [ -n "${INIT_2D_CSV}" ]; then
    INIT_FLAG="--init-from-2d-icp ${INIT_2D_CSV}"
fi

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${CODE}/transforms_icp.py \
            --h5 '${H5}' \
            --chunk-size-s ${CHUNK_SIZE_S} \
            --anchor-bin ${ANCHOR_BIN} \
            --out-dir '${OUT_DIR}' \
            ${INIT_FLAG}"

echo "[tx_icp] done at $(date)"
