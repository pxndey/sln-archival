#!/bin/bash
# Cross-recording bin-0 ICP. Pass REF_H5 + OTHER_H5_GLOB + OUT_DIR via --export,
# e.g.:
#   sbatch --export=ALL,\
#REF_H5=/scratch/ap7151/neurips-week/01_localization/h5/AL032_2019-11-21.h5,\
#OTHER_H5_GLOB="/scratch/ap7151/neurips-week/01_localization/h5/AL032_2019-1[12]*.h5 /scratch/ap7151/neurips-week/01_localization/h5/AL032_2020*.h5",\
#OUT_DIR=/scratch/ap7151/neurips-week/04_matching/results/cross \
#       slurm/icp_cross_recording.sbatch

#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --job-name=icp_cross
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/icp_cross_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/icp_cross_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${REF_H5:-}" ]; then
    echo "ERROR: REF_H5 env var not set." >&2
    exit 2
fi
if [ -z "${OTHER_H5_GLOB:-}" ]; then
    echo "ERROR: OTHER_H5_GLOB env var not set." >&2
    exit 2
fi
if [ -z "${OUT_DIR:-}" ]; then
    echo "ERROR: OUT_DIR env var not set." >&2
    exit 2
fi
CHUNK_SIZE_S="${CHUNK_SIZE_S:-1.0}"

CODE=/scratch/ap7151/neurips-week/04_matching
echo "[icp_cross] REF=${REF_H5}  OTHERS=${OTHER_H5_GLOB}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${CODE}/icp_cross_recording.py \
            --ref-h5 '${REF_H5}' \
            --other-h5 ${OTHER_H5_GLOB} \
            --chunk-size-s ${CHUNK_SIZE_S} \
            --out-dir '${OUT_DIR}'"

echo "[icp_cross] done at $(date)"
