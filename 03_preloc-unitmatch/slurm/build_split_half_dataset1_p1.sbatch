#!/bin/bash
# Stage 1 of split-half UnitMatch: build half1/half2 pseudo-session dirs
# from the existing iblsorter+bombcell sort of dataset1_p1. CPU-only;
# uses the pytorch-ibl.ext3 overlay because that is where this project's
# extra-motion config helpers (and numpy>=2) live.

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=build_split_dataset1_p1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/build_split_dataset1_p1_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/build_split_dataset1_p1_%j.err

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

SCRIPT=/scratch/ap7151/neurips-week/03_preloc-unitmatch/code/build_split_half.py
SESSION=${SESSION:-dataset1_p1}

echo "[build_split] SESSION=${SESSION}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${SCRIPT} --session ${SESSION}"

echo "[build_split] done at $(date)"
