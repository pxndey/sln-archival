#!/bin/bash
# Repack two manual_AL032 H5s whose partial waveforms_tpca dataset was left
# after a disk-full crash. Drops that dataset and rewrites to reclaim space.
#
#   sbatch repack_partial_tpca.sbatch
# (or with overrides:)
#   sbatch --account=... --partition=... repack_partial_tpca.sbatch

#SBATCH --account=torch_pr_62_general
#SBATCH --partition=cs
#SBATCH --job-name=manual_al032_repack
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/manual_al032_repack_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/manual_al032_repack_%j.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

echo "[repack] JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/al032_manual/repack_partial_tpca.py \
                manual_AL032_2020-01-07 manual_AL032_2020-03-19"

echo "[repack] done at $(date)"
