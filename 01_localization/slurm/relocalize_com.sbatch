#!/bin/bash
# Re-localize one session with Center-of-Mass on TPCA-cleaned dense waveforms
# (writes xy_global_com / xy_local_com to the existing H5).
#   SESSION=AL032_2020-06-03 sbatch slurm/relocalize_com.sbatch
# Optional: OVERWRITE=1 to overwrite existing CoM datasets.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=reloc_com
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/reloc_com_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/reloc_com_%x_%j.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

EXTRA_ARGS=""
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --overwrite"
fi

echo "[reloc_com.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[reloc_com.sbatch] EXTRA_ARGS=${EXTRA_ARGS}"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/relocalize_com.py \
                --session ${SESSION} ${EXTRA_ARGS}"

echo "[reloc_com.sbatch] done at $(date)"
