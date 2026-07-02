#!/bin/bash
# Re-localize one session with TPCA-cleaned waveforms (writes
# xyz_global_tpca / alpha_tpca / xyz_local_tpca to the existing H5).
# 24 CPU / 128 GB / 1 h.
#   SESSION=AL032_2020-06-03 sbatch slurm/relocalize_clean.sbatch
# Optional: OVERWRITE=1 to overwrite existing tpca-localization datasets.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=reloc_clean
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/reloc_clean_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/reloc_clean_%x_%j.err
# Mail flags intentionally omitted — emails come from notify_relocalize_done.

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

echo "[reloc_clean.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[reloc_clean.sbatch] EXTRA_ARGS=${EXTRA_ARGS}"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/relocalize_clean.py \
                --session ${SESSION} ${EXTRA_ARGS}"

echo "[reloc_clean.sbatch] done at $(date)"
