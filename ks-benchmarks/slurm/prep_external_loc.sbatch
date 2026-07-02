#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=prep_ext_loc
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/prep_ext_loc_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/prep_ext_loc_%x_%j.err

# Build outputs/prep/${SESSION}/ext_loc.npz from the 01_localization H5.
# Pure CPU — just an H5 read + tiny .npz write.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[prep_ext_loc] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/prep_external_loc.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[prep_ext_loc] done at $(date)"
